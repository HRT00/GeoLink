# GeoLink demo: sources and scope

This site accompanies **GeoLink: A 3D-aware Framework to Improve Generalization for Cross-view Geo-localization**, ACM Multimedia 2026.

## Paper evidence

- Paper version: [arXiv:2604.13183v4](https://arxiv.org/html/2604.13183v4), revised August 22, 2026.
- [Original source archive](https://arxiv.org/src/2604.13183v4).
- DOI: [10.1145/3767308.3835330](https://doi.org/10.1145/3767308.3835330).
- Table 2 supplies all six Drone-to-Satellite transfer settings (nine methods).
- Table 3 supplies the four reported Satellite-to-Drone transfer settings (nine methods). Missing transfer settings are not interpolated or presented as measured results.
- Table 4 supplies the four adverse-weather conditions (four methods), University-1652 to SUES-200, Drone-to-Satellite.
- All result values are parsed from the paper's HTML, without manual retyping. Delta values are computed in **percentage points** against the strongest non-GeoLink result for the selected metric and setting. Baselines may differ between settings. GeoLink is not claimed to win every metric: the explorer preserves the Table 3 DenseUAV-to-SUES Recall@1 result below CV-Cities, and the Table 2 University-to-DenseUAV AP result below CV-Cities.
- Cross-area SUES-200 scores are averaged over the four altitudes listed in the paper. Figure 5's qualitative examples specifically use 150 m; they are not per-query explanations of aggregate Table 4 scores.

## Images

Original `overview.webp`, `motivation_new.webp`, `pca.webp`, `TSNE.webp`, and `comp.webp` come from the PNG assets in the arXiv v4 source archive. WebP conversion is lossless.

The three weather comparisons use exact rectangular crops of original Figure 5. Inputs, GeoLink feature maps, CV-Cities feature maps, and original rectangular annotations retain the published pixels. A slider reveals the two methods; it does not calculate new features. PCA colors are not calibrated probabilities. Crop coordinates and source hashes are recorded in [assets/provenance.json](assets/provenance.json).

`framework-v2.png` and `motivation-v2.png` are conceptual visual redesigns produced with the built-in imagegen tool at the authors' request. Their scene illustrations are explanatory, not new dataset samples, predictions, or experimental evidence. The framework explicitly separates training and inference, with query and gallery as parallel inputs to a shared image encoder. The MME inset is summarized as gated expert fusion plus a shared expert. The original diagrams remain available in the expandable section. Full generation prompts and the scientific correction are retained in [tools/demo/FIGURE_PROMPTS.md](https://github.com/HRT00/GeoLink/blob/main/tools/demo/FIGURE_PROMPTS.md).

The figure PDF downloads embed the PNGs; they are **raster PDFs, not editable vector diagrams**. The original paper and poster have not been overwritten.

## Point-cloud demo

Source: [GeoLink-3D](https://huggingface.co/datasets/ZhangHY/GeoLink-3D), pinned revision `076d58790e260f6d025433c4e6eaf52549c132dc`.

Three real COLMAP-format samples are used:

| Dataset | Released sample | Original points | Displayed points |
| --- | --- | ---: | ---: |
| University-1652 | `Univerisity-1652-3D/0839_group0/points3D.txt` | 17,525 | 12,000 |
| SUES-200 | `SUES-200-3D/150/drone150_colmap_output/0001_group0/points3D.txt` | 13,427 | 12,000 |
| DenseUAV | `DenseUAV-3D/000000_group0/points3D.txt` | 7,373 | 7,299 |

The source's `Univerisity` directory spelling is retained. The farthest 1% of points from the median center are omitted for display. Up to 12,000 points are selected with random seed 2026, centered, and uniformly scaled. Original RGB values are preserved. The viewer rotates the resulting points; it does not synthesize scene geometry, run VGGT, or calculate descriptors. These display samples differ from the paper's 1,024-point, color-free encoder inputs. The film uses a further 2× subsampling of the University-1652 display sample.

## Overview film

The 50-second silent film has English captions and chapter navigation. It combines original Figure 5 image panels, the released University-1652 cloud, a conceptual inference schematic, and exact Table 2 Recall@1 values. The opening weather example and the later point cloud are separate examples, not a claimed reconstruction pair. Chapter 5 compares GeoLink with the strongest baseline separately in each transfer setting; the chart uses a fixed 0–100% axis.

The film is an explainer, **not a recording of live inference**. No fabricated retrieval scores, rankings, or synthetic benchmark measurements are shown. Rendering code is in `tools/demo/render_film.py`.

## Credits

The academic project-page structure and chaptered overview presentation are inspired by [GraceBench](https://iaie-physicalai.github.io/GraceBench/). The website HTML, CSS, JavaScript, and film implementation were written for GeoLink; GraceBench code, video, and figures were not copied. Underlying research and dataset assets retain their original rights and attribution.

## Conference logo

`assets/acm-mm-2026.png` is the unmodified original conference logo from https://2026.acmmm.org/assets/LOGO-ACM-2026-V2.png, referenced by the official conference header. It is displayed proportionally with its original colors. The mark belongs to its respective owner.
