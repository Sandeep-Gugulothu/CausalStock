#!/bin/bash


declare -A full_name_dict=(
    # ["CMCSA"]="Comcast Corporation"
    # ["SCHW"]="The Charles Schwab Corporation"
    # ["AEP"]="American Electric Power Company, Inc."
    # ["EQIX"]="Equinix, Inc."
    # ["TGT"]="Target Corporation"
    # ["RDS-B"]="Royal Dutch Shell plc"
    # ["SNP"]="China Petroleum & Chemical Corporation (Sinopec)"

)
# sorted_keys=($(echo "${!full_name_dict[@]}" | tr ' ' '\n' | sort))

for key in "${!full_name_dict[@]}"

do

    output=0


    while true; do

        tsocks python gpt_test3.py --stock_id "$key" 
        # tsocks python gpt_test.py --stock_id "$key"
        output=$(head -c 1 output_flag_cn1.txt)
        echo "$output"
        if [ "$output" == "1" ]; then
            break
        fi
    done

    echo "Finished: $key"

done



