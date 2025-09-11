import optuna
import tempfile
import os
from ultralytics import YOLO
from pathlib import Path
import yaml
import shutil

def objective(trial):
    """
    Optuna objective function for YOLO11 hyperparameter optimization.
    
    Args:
        trial: Optuna trial object
        
    Returns:
        float: Validation mAP50-95 score (metric to maximize)
    """
    
    # Suggest hyperparameters
    hyperparams = {
        # Learning rate parameters
        'lr0': trial.suggest_float('lr0', 1e-5, 1e-1, log=True),
        'lrf': trial.suggest_float('lrf', 0.001, 0.1),
        'momentum': trial.suggest_float('momentum', 0.6, 0.98),
        'weight_decay': trial.suggest_float('weight_decay', 0.0, 0.001),
        
        # Optimizer
        'optimizer': trial.suggest_categorical('optimizer', ['SGD', 'Adam', 'AdamW', 'RMSProp']),
        
        # Batch size and image size
        'batch': trial.suggest_categorical('batch', [4, 8, 16]),
        
        # Loss function weights
        'box': trial.suggest_float('box', 0.5, 10.0),
        'cls': trial.suggest_float('cls', 0.1, 2.0),
        'dfl': trial.suggest_float('dfl', 0.5, 3.0),
        
        # Data augmentation parameters
        'hsv_h': trial.suggest_float('hsv_h', 0.0, 0.1),
        'hsv_s': trial.suggest_float('hsv_s', 0.0, 0.9),
        'hsv_v': trial.suggest_float('hsv_v', 0.0, 0.9),
        'degrees': trial.suggest_float('degrees', 0.0, 45.0),
        'translate': trial.suggest_float('translate', 0.0, 0.5),
        'scale': trial.suggest_float('scale', 0.0, 0.9),
        'shear': trial.suggest_float('shear', 0.0, 10.0),
        'perspective': trial.suggest_float('perspective', 0.0, 0.001),
        'flipud': trial.suggest_float('flipud', 0.0, 1.0),
        'fliplr': trial.suggest_float('fliplr', 0.0, 1.0),
        'mosaic': trial.suggest_float('mosaic', 0.0, 1.0),
        'mixup': trial.suggest_float('mixup', 0.0, 1.0),
        'cutmix': trial.suggest_float('cutmix', 0.0, 1.0),
        
        # Training schedule
        'cos_lr': trial.suggest_categorical('cos_lr', [True, False]),
        'warmup_epochs': trial.suggest_float('warmup_epochs', 0.0, 5.0),
        'warmup_momentum': trial.suggest_float('warmup_momentum', 0.5, 0.95),
        'warmup_bias_lr': trial.suggest_float('warmup_bias_lr', 0.01, 0.2),
        
        # Regularization
        'dropout': trial.suggest_float('dropout', 0.0, 0.5),
        'close_mosaic': trial.suggest_int('close_mosaic', 0, 20),
    }

    trial_name = f"trial_{trial.number}"
    project_dir = f"optuna_trials"
    
    try:
        # Load model
        model = YOLO('yolo11x.pt')
        
        # Train with suggested hyperparameters
        results = model.train(
            data='bass_dataset.yml',
            epochs=1000,  # Reduced epochs for faster optimization
            name=trial_name,
            project=project_dir,
            patience=10,  # Early stopping
            verbose=False,  # Reduce output clutter
            plots=False,   # Disable plots to save time
            save=True,    # Don't save intermediate models
            cache=True,    # Enable caching for faster data loading
            **hyperparams  # Apply suggested hyperparameters
        )
        
        # Extract validation mAP50-95
        val_map = results.results_dict.get('metrics/mAP50-95(B)', 0.0)

        trial_dir = Path(project_dir) / trial_name
        if trial_dir.exists():
            shutil.rmtree(trial_dir)
            
        return val_map
        
    except Exception as e:
        print(f"Trial {trial.number} failed with error: {e}")
        return 0.0  # Return 0 for failed trials

def optimize_yolo_hyperparameters(n_trials=100, timeout=None):
    """
    Run Optuna optimization for YOLO11 hyperparameters.
    
    Args:
        n_trials (int): Number of optimization trials
        timeout (int): Maximum time in seconds (None for no limit)
    """
    
    sampler = optuna.samplers.TPESampler(n_startup_trials=100)
    study = optuna.create_study(
        direction='maximize',
        study_name='yolo11_bass_detector_optimization',
        sampler=sampler,
        storage='sqlite:///yolo_optimization_9_10.db',
        load_if_exists=True
    )
    
    study.optimize(
        objective, 
        n_trials=n_trials, 
        timeout=timeout,
        show_progress_bar=True
    )
    
    print(f"Number of finished trials: {len(study.trials)}")
    print(f"Best trial: {study.best_trial.number}")
    print(f"Best validation mAP50-95: {study.best_value:.4f}")
    
    print("\nBest hyperparameters:")
    for key, value in study.best_params.items():
        print(f"  {key}: {value}")
    
    # Save best parameters to YAML file
    best_params_file = 'best_hyperparameters.yaml'
    with open(best_params_file, 'w') as f:
        yaml.dump(study.best_params, f, default_flow_style=False)
    print(f"\nBest parameters saved to: {best_params_file}")
    
    return study

def train_final_model(hyperparams_file='best_hyperparameters.yaml'):
    """
    Train the final model with optimized hyperparameters.
    
    Args:
        hyperparams_file (str): Path to YAML file with best hyperparameters
    """
    
    # Load best hyperparameters
    with open(hyperparams_file, 'r') as f:
        best_params = yaml.safe_load(f)
    
    print("Training final model with optimized hyperparameters...")
    print("Best parameters:")
    for key, value in best_params.items():
        print(f"  {key}: {value}")
    
    # Train final model
    model = YOLO('yolo11x.pt')
    results = model.train(
        data='bass_dataset.yml',
        epochs=1000,  # Full training
        name='yolo_bass_detector_optimized',
        patience=25,
        **best_params
    )
    
    print("Final model training completed!")
    return results

if __name__ == '__main__':
    # Run optimization
    study = optimize_yolo_hyperparameters(n_trials=1000)
    
    # Optionally train final model with best parameters
    train_final = input("\nTrain final model with best parameters? (y/n): ")
    if train_final.lower() == 'y':
        train_final_model()
