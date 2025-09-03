import pycuda.autoinit
import pycuda.driver as drv
from pycuda.compiler import SourceModule
import numpy as np
import time
import subprocess
import os
from datetime import datetime
import signal
import sys


LOADING = 0.95  #0.95  #0.8

# CUDA核函数：执行密集型浮点运算以负载CUDA核心
cuda_kernel = """
__global__ void cuda_stress_kernel(float *a, float *b, float *c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // 执行密集计算以保持核心忙碌
        for (int i = 0; i < 50000; i++) {
            c[idx] = sqrtf(sinf(a[idx]) * cosf(b[idx]) + tanf(a[idx] * 0.5f));
            a[idx] = c[idx] * 0.9999f + a[idx] * 0.0001f;
            b[idx] = c[idx] * 0.0001f + b[idx] * 0.9999f;
        }
    }
}
"""

cuda_kernel1 = """
__global__ void cuda_stress_kernel(float *a, float *b, float *c, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // 大幅增加循环次数（从5万→50万），并加入更复杂的计算逻辑
        for (int i = 0; i < 500000; i++) {  // 循环次数×10
            // 增加多步浮点运算，叠加 Tensor Core 可加速的操作（如矩阵乘）
            float val = a[idx] * 0.999 + b[idx] * 0.001;
            val = sinf(val) * cosf(val) + tanf(val) * sqrtf(val + 1e-5);
            val = val * 0.5 + c[idx] * 0.5;
            // 增加显存读写频率（反复更新a/b/c，提升内存控制器负载）
            a[idx] = val * 0.9999f + a[idx] * 0.0001f;
            b[idx] = val * 0.0001f + b[idx] * 0.9999f;
            c[idx] = val;
        }
    }
}
"""


# 优化线程配置
def calculate_thread_config(target_core_percentage, total_cores, cores_per_sm):
    target_cores = int(total_cores * (target_core_percentage / 100.0))
    target_cores = max(1024, target_cores)  # 最小数据量确保显存负载
    threads_per_block = 1024  # 适配Ampere架构的SM
    total_threads = int(target_cores * 1.5)  # 增加数据量，提升显存带宽
    total_threads = ((total_threads + threads_per_block - 1) // threads_per_block) * threads_per_block
    blocks = total_threads // threads_per_block
    return {
        "target_percentage": target_percentage,
        "target_cores": target_cores,
        "threads_per_block": threads_per_block,
        "blocks": blocks,
        "total_threads": total_threads
    }


# 编译CUDA核函数
mod = SourceModule(cuda_kernel)
stress_kernel = mod.get_function("cuda_stress_kernel")

def get_gpu_core_count():
    """获取GPU的总CUDA核心数"""
    try:
        # 获取GPU设备
        device = drv.Device(0)
        attrs = device.get_attributes()
        
        # 获取SM数量
        sm_count = attrs[drv.device_attribute.MULTIPROCESSOR_COUNT]
        
        # 根据计算能力确定每个SM的核心数
        compute_capability = device.compute_capability()
        major = compute_capability[0]
        
        # 不同架构每个SM的核心数
        if major >= 9:  # Hopper及以上
            cores_per_sm = 128
        elif major == 8:  # Ampere
            cores_per_sm = 128
        elif major == 7:  # Volta
            cores_per_sm = 128
        elif major == 6:  # Pascal
            cores_per_sm = 128
        elif major == 5:  # Maxwell
            cores_per_sm = 128
        elif major == 3:  # Kepler
            cores_per_sm = 192
        else:  # 早期架构
            cores_per_sm = 8
        
        total_cores = sm_count * cores_per_sm
        gpu_name = device.name()
        
        return {
            "name": gpu_name,
            "total_cores": total_cores,
            "sm_count": sm_count,
            "cores_per_sm": cores_per_sm,
            "compute_capability": compute_capability
        }
    except Exception as e:
        print(f"Get GPU info error: {str(e)}")
        return None

def calculate_thread_config(target_core_percentage, total_cores, cores_per_sm):
    """根据目标核心百分比计算线程配置"""
    # 计算目标核心数
    target_cores = int(total_cores * (target_core_percentage / 100.0))
    target_cores = max(32, target_cores)  # 确保至少有一个线程束
    
    # 每个线程块的线程数（32的倍数，CUDA warp大小）
    threads_per_block = 256
    
    # 计算所需的线程总数（基于核心数估算）
    # 假设每个线程对应一定数量的核心（简化模型）
    total_threads = int(target_cores * LOADING)  # 经验系数，根据实际情况调整
    total_threads = ((total_threads + threads_per_block - 1) // threads_per_block) * threads_per_block
    
    # 计算线程块数量
    blocks = total_threads // threads_per_block
    
    return {
        "target_percentage": target_core_percentage,
        "target_cores": target_cores,
        "threads_per_block": threads_per_block,
        "blocks": blocks,
        "total_threads": total_threads
    }

def run_gpu_monitor(log_file, duration):
    """启动nvidia-smi监控进程"""
    cmd = [
        "nvidia-smi",
        "--query-gpu=timestamp,name,temperature.gpu,utilization.gpu,utilization.memory,power.draw",
        "--format=csv",
        "-l", "1"  # 每秒记录一次
    ]
    
    with open(log_file, "w") as f:
        process = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    
    # 设置定时器终止监控
    def stop_monitor():
        try:
            process.terminate()
        except Exception:
            pass
    
    import threading
    timer = threading.Timer(duration + 2, stop_monitor)
    timer.start()
    
    return process, timer

def analyze_monitor_data(log_file):
    """分析监控数据，提取关键指标"""
    if not os.path.exists(log_file):
        return None
    
    max_temp = 0
    total_gpu_util = 0
    total_mem_util = 0
    total_power = 0.0
    count = 0
    
    with open(log_file, "r") as f:
        for line in f:
            if "timestamp" in line:  # 跳过标题行
                continue
            parts = [p.strip() for p in line.strip().split(",")]
            if len(parts) < 6:
                continue
                
            try:
                # 提取数据
                temp = int(parts[2])
                gpu_util = int(parts[3].split()[0])  # 提取百分比数值
                mem_util = int(parts[4].split()[0])
                power = float(parts[5].split()[0])
                
                # 更新统计
                max_temp = max(max_temp, temp)
                total_gpu_util += gpu_util
                total_mem_util += mem_util
                total_power += power
                count += 1
            except Exception:
                continue
    
    if count == 0:
        return None
    
    return {
        "max_temperature": max_temp,
        "avg_gpu_utilization": round(total_gpu_util / count, 1),
        "avg_memory_utilization": round(total_mem_util / count, 1),
        "avg_power_draw": round(total_power / count, 1),
        "sample_count": count
    }

def run_stress_test(target_percentage, duration, gpu_info, log_dir):
    """运行指定负载比例的压力测试"""
    # 创建日志目录
    os.makedirs(log_dir, exist_ok=True)
    
    # 计算线程配置
    thread_config = calculate_thread_config(
        target_percentage, 
        gpu_info["total_cores"],
        gpu_info["cores_per_sm"]
    )
    
    print(f"\n=== Start testing: {target_percentage}% ===")
    print(f"GPU: {gpu_info['name']} (Total Cores: {gpu_info['total_cores']})")
    print(f"Target Cores: {thread_config['target_cores']}")
    print(f"Config: threads: {thread_config['blocks']} blocks x {thread_config['threads_per_block']} threads/per block = {thread_config['total_threads']}")
    print(f"Run times: {duration} seconds...")
    
    # 准备数据
    n = thread_config["total_threads"]
    a = np.random.rand(n).astype(np.float32) * 1.0
    b = np.random.rand(n).astype(np.float32) * 1.0
    c = np.empty_like(a)
    
    # 分配GPU内存
    a_gpu = drv.mem_alloc(a.nbytes)
    b_gpu = drv.mem_alloc(b.nbytes)
    c_gpu = drv.mem_alloc(c.nbytes)
    
    # 复制数据到GPU
    drv.memcpy_htod(a_gpu, a)
    drv.memcpy_htod(b_gpu, b)
    
    # 启动监控
    monitor_log = os.path.join(log_dir, f"monitor_{target_percentage}p.log")
    monitor_process, monitor_timer = run_gpu_monitor(monitor_log, duration)
    
    try:
        # 执行压力测试
        start_time = time.time()
        
        while time.time() - start_time < duration:
            # 调用核函数
            stress_kernel(
                a_gpu, b_gpu, c_gpu, np.int32(n),
                block=(thread_config["threads_per_block"], 1, 1),
                grid=(thread_config["blocks"], 1)
            )
            # 同步以确保计算完成
            drv.Context.synchronize()
            
            # 如果测试时间较短，不需要多次循环
            if duration < 5:
                break
        
        # 计算实际测试时间
        actual_duration = round(time.time() - start_time, 2)
        
        # 从GPU复制结果回来（验证用）
        drv.memcpy_dtoh(c, c_gpu)
        
        # 分析监控数据
        monitor_data = analyze_monitor_data(monitor_log)
        
        print(f"Finish tests，time consumes: {actual_duration} seconds")
        if monitor_data:
            print(f"Max Temperature: {monitor_data['max_temperature']}°C")
            print(f"Everage GPU usage: {monitor_data['avg_gpu_utilization']}%")
            print(f"Everage Memory usage: {monitor_data['avg_memory_utilization']}%")
            print(f"Everage Power consume: {monitor_data['avg_power_draw']}W")
        
        return {
            "target_percentage": target_percentage,
            "thread_config": thread_config,
            "duration": actual_duration,
            "monitor_data": monitor_data
        }
        
    finally:
        # 清理资源
        monitor_timer.cancel()
        try:
            monitor_process.terminate()
        except Exception:
            pass
        
        # 释放GPU内存
        a_gpu.free()
        b_gpu.free()
        c_gpu.free()

def main():
    # 测试配置
    target_percentages = [100, 100]  # 要测试的负载比例
    test_duration = 600  # 每个测试持续时间(秒)
    #log_dir = f"cuda_test_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    log_dir = f"cuda_test_{datetime.now().strftime('%H')}"
    
    # 注册信号处理程序
    def signal_handler(sig, frame):
        print("\n收到终止信号，正在清理资源...")
        sys.exit(0)
    
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # 获取GPU信息
    gpu_info = get_gpu_core_count()
    if not gpu_info:
        print("Err: Get GPU info failed，quit")
        return
    

    print(f"LOADING: {LOADING}")
    print(f"GPU: {gpu_info}")
    print(f"Test target percent: {target_percentages}%")
    print(f"Each test time: {test_duration} seconds")
    print(f"Log save as: {log_dir}\n")
    
    # 运行所有测试
    results = []
    for percentage in target_percentages:
        result = run_stress_test(percentage, test_duration, gpu_info, log_dir)
        if result:
            results.append(result)
    
    # 保存汇总报告
    report_file = os.path.join(log_dir, "summary_report.txt")
    with open(report_file, "w") as f:
        f.write(f"CUDA核心测试报告 - {datetime.now()}\n")
        f.write(f"GPU: {gpu_info['name']}\n")
        f.write(f"总CUDA核心数: {gpu_info['total_cores']}\n")
        f.write(f"计算能力: {gpu_info['compute_capability'][0]}.{gpu_info['compute_capability'][1]}\n")
        f.write(f"每个测试持续时间: {test_duration}秒\n")
        f.write("========================================\n\n")
        
        for res in results:
            f.write(f"测试负载比例: {res['target_percentage']}%\n")
            f.write(f"目标核心数: {res['thread_config']['target_cores']}\n")
            f.write(f"线程配置: {res['thread_config']['blocks']} 块, 每块 {res['thread_config']['threads_per_block']} 线程\n")
            f.write(f"实际测试时间: {res['duration']}秒\n")
            
            if res['monitor_data']:
                data = res['monitor_data']
                f.write(f"最高温度: {data['max_temperature']}°C\n")
                f.write(f"平均GPU利用率: {data['avg_gpu_utilization']}%\n")
                f.write(f"平均显存利用率: {data['avg_memory_utilization']}%\n")
                f.write(f"平均功耗: {data['avg_power_draw']}W\n")
            
            f.write("----------------------------------------\n\n")
    
    print(f"\nFinish all tests !")

if __name__ == "__main__":
    main()
    
