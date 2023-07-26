ps=(2 3 5 7)
types=(opca gifee manopt_tru manopt_tru_ret quasi)

for nk in "10 2" "30 5" "100 5" "100 10" "300 5" "300 10" "1000 5" "1000 10" "5000 5" "5000 10" "5000 100" "5000 200" "5000 300"
do
	set -- $nk
	for p in "${ps[@]}"
	do
		for type in "${types[@]}"
		do
			python3 run_grass_exp.py $1 $2 $p $type
		done
	done
done
