Download bass video [here](https://vimeo.com/515388373/99dee8df99)

To prepare the "frames" directory:

```
./split_mp4.sh
```

To create conda env and download dependencies:
```
conda create -n noaa_ai python=3.10
conda activate noaa_ai
pip install ultralytics optuna
```

To start collecting data:
```
python label_yolo.py
```

To launch hyperparameter optimization:
```
python optimize_yolo.py
```

To fine-tune:
```
python finetune_yolo.py
```

To evaluate and get the output video with labels:
```
python evaluate_yolo.py
```
