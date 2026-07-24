### A Simple Codebase for Clothes-Changing Person Re-identification.
####  [Clothes-Changing Person Re-identification with RGB Modality Only (CVPR, 2022)](https://arxiv.org/abs/2204.06890)

#### Requirements
- Python 3.6
- Pytorch 1.6.0
- yacs
- apex

#### CCVID Dataset
- [[BaiduYun]](https://pan.baidu.com/s/1W9yjqxS9qxfPUSu76JpE1g) password: q0q2
- [[GoogleDrive]](https://drive.google.com/file/d/1vkZxm5v-aBXa_JEi23MMeW4DgisGtS4W/view?usp=sharing)

#### Get Started
- Replace `_C.DATA.ROOT` and `_C.OUTPUT` in `configs/default_img.py&default_vid.py`with your own `data path` and `output path`, respectively.
- Run `script.sh`

#### Hybrid CNN + ViT backbone (optional)
Besides the plain ResNet50 CNN backbone, `configs/hybrid_cnn_vit_add_cels_cal.yaml` combines a
ResNet50 CNN branch (identical conv trunk + pooling to `models/img_resnet.py::ResNet50`) with a
pretrained ViT-Base/16 branch (`models/hybrid_backbone.py::HybridCNNViT`): the two pooled
features are concatenated and passed through a single shared BatchNorm1d. Everything else (CAL
loss, clothes classifier, train/test loops) is unchanged.
- Install the extra dependency: `pip install timm`.
- Run e.g. `python main.py --dataset prcc --cfg configs/hybrid_cnn_vit_add_cels_cal.yaml --gpu 0`.
  On first run, timm downloads the pretrained ViT-Base ImageNet-21k→1k weight matrix
  (`vit_base_patch16_224.augreg_in21k_ft_in1k`) from the HuggingFace Hub.
- Inputs are rectangular person crops (`DATA.HEIGHT: 384, WIDTH: 192`, the same aspect the
  ResNet50 config uses); `dynamic_img_size=True` makes timm interpolate the pretrained
  (224x224) position embeddings on the fly for this rectangular input.
- `MODEL.FEATURE_DIM` must equal `cnn.out_dim + vit.num_features` (4096 + 768 = 4864 with the
  default `maxavg` pooling) — the model raises a clear error at build time if they don't match.
- Use `smoke_test_model.py` to sanity-check any config (shapes, pretrained loading,
  forward/backward) on a random batch — it does not measure accuracy, only correctness.


#### Citation

If you use our code/dataset in your research or wish to refer to the baseline results, please use the following BibTeX entry.
    
    @inproceedings{gu2022CAL,
        title={Clothes-Changing Person Re-identification with RGB Modality Only},
        author={Gu, Xinqian and Chang, Hong and Ma, Bingpeng and Bai, Shutao and Shan, Shiguang and Chen, Xilin},
        booktitle={CVPR},
        year={2022},
    }

#### Related Repos

- [Simple-ReID](https://github.com/guxinqian/Simple-ReID)
- [fast-reid](https://github.com/JDAI-CV/fast-reid)
- [deep-person-reid](https://github.com/KaiyangZhou/deep-person-reid)
- [Pytorch ReID](https://github.com/layumi/Person_reID_baseline_pytorch)

