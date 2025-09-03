#!/bin/bash


while true
do
    sleep 1
    current_time=$(date +"%H:%M")
    echo "time: $(date)"

    if [[ "$current_time" > "18:30" || "$current_time" < "09:05" || ("$current_time" > "11:50" && "$current_time" < "13:35") ]]; then
        echo "wait 60s ..."
        sleep 60
    else 
        if [ -f "/home/zzbu/Codes/gpurun/rrr" ]; then
            echo "run:"
            python cool.py
            sleep 5
        else
            echo "wait 30s for rrr..."
            sleep 30
        fi
    fi
done
