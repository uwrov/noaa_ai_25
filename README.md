Download bass video [here](https://vimeo.com/515388373/99dee8df99)

```
conda create -n noaa_ai python=3.10
conda activate noaa_ai

mkdir sam2_dir
cd sam2_dir
git clone https://github.com/facebookresearch/sam2.git
cd sam2
pip install -e .
cd checkpoints
./download_ckpts.sh
cd ../../..

pip install diffusers==0.15.0
pip install transformers==4.29.2
pip install opencv-python matplotlib scikit-image

./split_mp4.sh
export PYTHONPATH=$PYTHONPATH:$PWD/sam2_dir/
```
