from ultralytics import YOLO

def train_bass_detector():
    model = YOLO('yolo11x.pt')

    data_config_path = 'bass_dataset.yml'
    num_epochs = 1000
    image_size = 896
    run_name = 'yolo_bass_detector_run'

    hyperparams = {
        'lr0': 7.090008145742249e-05,
        'lrf': 0.08200263530452956,
        'momentum': 0.862613365391971,
        'weight_decay': 0.00034640119911991216,
        'optimizer': 'AdamW',
        'batch': 4,
        'box': 5.251030101316513,
        'cls': 0.20463591019934427,
        'dfl': 1.407544145438307,
        'hsv_h': 0.08350250242451955,
        'hsv_s': 0.5676214559245413,
        'hsv_v': 0.21940925418858803,
        'degrees': 7.947189563955314,
        'translate': 0.08810725290226391,
        'scale': 0.22831046823968681,
        'shear': 4.93124937165628,
        'perspective': 0.0002494941682106324,
        'flipud': 0.45908304446125714,
        'fliplr': 0.22125502760396343,
        'mosaic': 0.7125718809125736,
        'mixup': 0.23979003631054785,
        'cutmix': 0.7653572727001482,
        'cos_lr': False,
        'warmup_epochs': 0.27905442409760606,
        'warmup_momentum': 0.6606772510320873,
        'warmup_bias_lr': 0.027728727172698052,
        'dropout': 0.3991099681993765,
        'close_mosaic': 19
    }

    model.train(
        data=data_config_path,
        epochs=num_epochs,
        imgsz=image_size,
        name=run_name,
        patience=10,
        **hyperparams
    )

if __name__ == '__main__':
    train_bass_detector()

