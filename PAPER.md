# Measuring Beach Use from a Fixed Webcam: Fused Semantic Segmentation and Person Detection at Kāʻanapali Beach, Maui

Draft: methodology and results. Working paper.

---

## Abstract

We present a lightweight computer-vision system that turns a fixed, publicly streaming beach webcam into a long-term record of beach use. A segmentation model labels every pixel in each frame as beach, water, or background, and a person detector locates each visible person; combining the two tells us not only how many people are present but where they are on the sand, in the water, or elsewhere. Located at Kāʻanapali Beach, Maui, with snapshots taken from 27 January to 19 October 2026 at 15-minute intervals (8.7 months) and joined to public weather data, the system produced a continuous occupancy record. Over 10,815 daytime frames contain 254,133 analyzed detections (mean 23.5 people per frame; 57.5% on the beach, 36.0% in the water, 6.5% elsewhere), with a median visible beach area of about 200 m² per person. Water occupancy tracks solar radiation and air temperature (r = 0.53 and 0.49). Joined with state visitor statistics, occupancy on the sand scales with island-wide visitor volume (r = 0.88) while occupancy in the water does not (r = −0.05): the sand crowd reflects how many tourists are present, the water crowd how warm it is. The approach is low-cost, scalable, and reproducible, and shows that a single fixed webcam can supply the kind of long-term occupancy record that coastal managers need to understand crowding and protect sensitive shorelines.

*Keywords:* beach use; occupancy; crowding; webcam remote sensing; semantic segmentation; object detection; SegFormer; YOLO; Hawaiʻi.

---

## 1. Introduction

Human populations are highly concentrated along coasts, with more than 2 billion people living within 100 kilometers of a coast at elevations below 100 m (Reimann et al., 2023). Coastal ecosystems provide critical provisioning, regulating, and cultural services while hosting a disproportionately large share of global biodiversity (Martínez et al., 2007; Nienaber and Imrie-Kuzu, 2025). Anthropogenic development increasingly constrains sandy coasts, with only 33% of sandy shores having less than 100 meters of infrastructure-free space (Lansu et al., 2024). As sea levels rise and shorelines retreat towards coastal developments, beaches have limited space to migrate landward, leading to "coastal squeeze" and the loss of coastal habitat and ecosystem functions (Silva et al., 2020). Sustainable management under the dual threats of intense human development and rapid climate change requires monitoring to understand both coastal dynamics and human presence. Beaches are dynamic socio-ecological systems where physical changes directly influence patterns of human use, behavior, and safety. However, traditional coastal monitoring focuses almost exclusively on physical geomorphology, ignoring how people use beaches (Schlacher et al., 2008). Quantifying beach occupancy provides critical metrics across space and time to inform recreation management, infrastructure planning, public safety, and policy (Epelde et al., 2021; Johnston-González et al., 2024; Sempere-Tortosa et al., 2024). Pairing long-term data on beach occupancy with environmental measurements helps to quantify public exposure to coastal and climate-related hazards, including shoreline erosion, flooding, extreme heat, and degraded water quality (Arnold et al., 2016; Morgan et al., 2000; Pathak et al., 2021; Roig-Munar et al., 2012). However, obtaining continuous, high-resolution beach dynamics and occupancy data over large spatial and temporal scales remains a persistent challenge.

Historically, monitoring beach dynamics and beach visitation relied on manual techniques, including field surveys, ground counts, and periodic aerial or satellite imagery (Provost et al., 2019; De Ruyck et al., 1997). These methods are labor-intensive, prone to human error, and temporally sparse, limiting their ability to capture continuously changing coastal environments and patterns of human activity. Fixed coastal cameras provide a relatively inexpensive and scalable platform for high-frequency and long-term monitoring. Coastal videometry has been widely used to characterize beach dynamics, including wave conditions, shoreline position, and beach morphology (Boak and Turner, 2005; Kim et al., 2020; Lippmann and Holman, 1989), while coastal imagery has also been used to quantify beach user density and patterns of use over months to years (Balouin et al., 2014; Johnston-González et al., 2024; Kammler and Schernewski, 2004). Recent advances in computer vision have expanded capabilities by automating the extraction of information from coastal imagery. Coupled with advancements in edge computing, these systems are no longer restricted to basic video streaming; modern machine learning models enable on-site execution of diverse vision tasks, ranging from real-time rip current identification to human pose estimation (Dumitriu et al., 2023; Maji et al., 2022). For coastal monitoring applications, this multi-task capability allows a single camera to simultaneously monitor physical coastal change and patterns of human use from a single, continuous stream. Employing computer vision models in real-world maritime environments introduces severe technical obstacles. Effective coastal monitoring requires a wide, long-distance field of view, making images inherently subject to extreme target scale variation, perspective distortion, target occlusion, changing illumination, and image quality deterioration from sun glare, rain, fog, haze, and sea spray (Muzammul and Li, 2025; Zou et al., 2023). These conditions make tiny object detection (TOD) challenging. Standard object detection models are benchmarked on general datasets like MS COCO, which classifies objects with an area below 32 by 32 pixels (1,024 square pixels) as "small" (Lin et al., 2014). Models pretrained on these datasets, such as the widely used YOLO variants, often struggle to detect humans from the long-distance perspectives required for meaningful coastal monitoring, where the majority of targets appear at much smaller scales (Jocher et al., 2026; Muzammul and Li, 2025; Nautiyal and Deshmukh, 2026). Addressing this TOD bottleneck has driven key architectural innovations. For example, Lin et al. (2017) demonstrated that Feature Pyramid Networks (FPNs) must utilize lower-level P2 and P3 layers to preserve the high-resolution feature maps essential for detecting small targets while maintaining big-picture context. In the coastal context, researchers have explored scale-matching techniques benchmarked against specialized datasets like TinyPerson (Yu et al., 2019) alongside inference-time image slicing pipelines such as Slicing Aided Hyper Inference (SAHI) (Akyon et al., 2022). However, significant gaps persist, as there are no open-source benchmarks evaluating TOD architectures in ground-based coastal imagery. Furthermore, efforts to spatially contextualize detections rely on rigid composite classes (e.g., "beach person") rather than pairing detection with dynamic shoreline segmentation. Consequently, existing methods struggle to generate the continuous, spatially-precise data required to understand how human behavior responds to environmental drivers like ambient temperature.

The objective of this work is to quantify continuous beach occupancy and crowding at Kāʻanapali Beach, Maui, from a single fixed webcam. Specifically, we (i) detect people in every usable frame with a tiny-object person detector, (ii) segment the same frame into beach, water, and background, and (iii) fuse the two to produce per-frame counts of people on the sand, in the water, and elsewhere, over an 8.7-month record, at 15-minute resolution. Joined with public meteorological data, these counts yield beach area per capita, time-of-day and seasonal occupancy curves, and weather-conditional water use: a continuously sampled occupancy record for this beach. This work makes four contributions. First, a fused segmentation–detection framework unifies person detection and semantic segmentation on a single fixed camera: both models consume byte-identical pixel-masked frames, so every person detection is assigned a spatiotemporally aligned location class (beach, water, or other) by sampling the semantic mask at the box's foot point. Second, a dual-task annotation dataset supports both a tiny-object person detector and a dense waterline segmenter: 1,375 images with 16,599 person boxes and 175 segmentation frames, with a missing-label policy that treats unannotated backgrounds as unknown rather than negative (Xu et al., 2019), and held-out test validation for both tasks. Third, an 8.7-month longitudinal record of roughly 10,800 frames of beach occupancy at Kāʻanapali Beach (January 27 – October 19, 2026, 15-minute cadence) demonstrates that a lightweight, edge-deployable pipeline can operate continuously across the storm events, rainfall, and seasonal temperature range of the record, including a verification that both models observed exactly the same frames. Fourth, this constitutes a first continuous occupancy record for the site, beach area per capita, time-of-day and seasonal occupancy curves, weather-conditional water use, water use during brown-water advisories, and the coupling of beach use to island-wide visitor volume, establishing a baseline for continuous, remote measurement of coastal use.



## 2. Data and Methods

### 2.1 Data

#### 2.1.1 Study Area

Kāʻanapali Beach lies on the leeward (west) coast of Maui, Hawaiʻi (roughly 20.92° N, 156.69° W; Figure 0a). At about 5 km long, it is one of the island's most heavily used resort beaches. Heavy and growing use strains sensitive coastal resources: green sea turtles and Hawaiian monk seals use the nearby waters and shoreline, and a fringing reef fronts the central beach. Seasonal weather shifts when and how the beach can be used; the November–March wet season brings storm surges and swell-driven changes in beach width and water line that reshape the usable sand. The webcam is mounted at The Whaler resort condos on Kāʻanapali Beach near the middle of the beach and looks northwest along the shoreline, covering roughly 150 m of beachfront (Figure 0b). Weather covariates come from the Hawaiʻi Climate Data Portal (HCDP), station 0131 at the Lahaina Wastewater Treatment Plant (WTP; roughly 4 km inland, 244 m elevation), the nearest Hawaiʻi Mesonet weather station.

![Figure 0a: Study area, location of Kāʻanapali Beach on Maui (PLACEHOLDER MAP).](figures/study_area_map_maui.png)

![Figure 0b: Site detail, camera position, camera field of view (PLACEHOLDER MAP).](figures/study_area_map_site.png)

#### 2.1.2 Coastal Camera Imagery

The source is the “Maui Live” webcam operated by WhalerCondo.net, overlooking Kāʻanapali Beach (Lahaina, Maui, Hawaiʻi). Frames are 1912 × 1080 px JPEGs captured every 15 minutes. The camera's key properties are listed in Table 1.

Table 1: Properties of the analyzed webcam frame record.

| Property | Value |
|---|---|
| Daytime Frames | 10,815 |
| Capture window (UTC) | 2026-01-27 22:29:35 → 2026-10-20 04:34:06 |
| Capture window (HST) | 2026-01-27 12:29 → 2026-10-19 18:34 |

Because each frame is a single 15-minute snapshot, the record undercounts people who are present only between captures and overcounts people who remain in view across several frames; the occupancy figures therefore describe how many people are present at a sampling instant, not how many people visited the beach.

#### 2.1.3 Image preparation

The raw captures pass three preparation steps, which reduce them to the 10,815 analyzed day frames used throughout the paper. First, night frames are removed: mean Hue–Saturation–Value (HSV) saturation cleanly identifies them, because infrared (IR) night frames are entirely grayscale (saturation of zero) while even dark storm frames keep saturation of at least 26, so a threshold of 5.0 separates them where a brightness threshold would fail. Second, the analyzable scene is bounded by a region-of-interest (ROI) polygon, and a small exclusion triangle masks a persistently misclassified palm-canopy patch. Third, the livestream went down repeatedly during the record, leaving data gaps of hours to days (longest roughly two weeks); a further 247 frames corrupted by these outages are dropped before analysis.

#### 2.1.4 Model Training and Evaluation Data

The two models are trained and evaluated on two labeled sets. The segmentation label set contains 175 frames (121 train, 35 validation, 19 test), all captured during a single week, November 15–23, 2025, across four classes: background, palm canopy, beach, and water. During preprocessing, pixels outside the ROI polygon are forced to background. The detection label set contains 1,375 images (969 train, 272 validation, 134 test) carrying 16,599 person bounding boxes, about twelve per image. The webcam portion spans September 2, 2025 through March 23, 2026; the remaining images come from the TinyPerson dataset (Yu et al., 2019) to add scene diversity. The webcam frames in this set straddle a one-time camera repositioning in late January 2026, so the training images are not all strictly from the same vantage point.

"""I need to mention how I annotated in this paper: 1st, I boxed in 

#### 2.1.5 External data

Two external datasets provide the weather and advisory context used in the analysis: the HCDP weather-station record and the DOH Brown Water Advisory log.

Weather comes from the Hawaiʻi Climate Data Portal (HCDP), the public archive of the Hawaiʻi Mesonet, a state-wide network of automated weather stations. We use station 0131 at the Lahaina Wastewater Treatment Plant (20.8907, −156.6549, 244 m elevation, roughly 4 km inland of the camera) because it is the closest Hawaiʻi Mesonet station to the study site, and because it reports every variable the analysis needs at a resolution fine enough to join against 15-minute frames: air temperature and relative humidity (each from two redundant sensors), wind speed, 5-minute rainfall totals, and solar radiation measured by an on-site pyranometer as incoming shortwave radiation (W/m²). The station record covers the entire image window at 5-minute intervals. The 4 km inland separation and 244 m elevation difference mean the station is warmer and slightly drier than the immediate shoreline; we treat its values as covariates that co-vary with beach weather rather than exact on-beach measurements.

Table 2: External data sources joined to the frame record.

| Source | Content | Coverage | Resolution |
|---|---|---|---|
| HCDP station 0131 (Lahaina WTP; 20.8907, −156.6549) | air temp (2 sensors), relative humidity (RH; 2 sensors), wind speed, 5-min rainfall, incoming shortwave radiation | 2025-12-31 → 2026-10-21 | 5 min |
| Hawaiʻi Department of Health (DOH), Clean Water Branch | Brown Water / beach advisories (issuance–cancellation) | full archive; 2026 used here | events |
| Hawaii DBEDT monthly visitor statistics | Maui island visitor arrivals and average daily census | Jan–Sep 2026 | monthly |

Advisory history comes from the Hawaiʻi Department of Health Clean Water Branch, the agency that issues Brown Water Advisories warning the public that storm runoff has made coastal water unsafe. It is the only official source of brown-water advisories for Hawaiʻi: advisories are issued and later cancelled through the same feed, so the log yields exact start and end times for every advisory that touched the Maui coast, including the island-wide events that covered the camera view.

### 2.2 Model training and analysis

#### 2.2.1 Semantic segmentation

The segmentation model is a pre-trained neural network (SegFormer-B2, Xie et al., 2021) that we fine-tuned to assign every pixel in each frame to one of four land-cover classes: beach, water, background, or the overhanging palm canopy. Because it labels every pixel at once, it produces a complete land-cover map of the whole beach with no uncovered gaps, a key advantage over any method that only reports where people are. After fine-tuning, its predictions agreed with the hand-labeled ground truth to near-perfect accuracy, as measured by Intersection-over-Union (IoU): the fraction of the combined predicted-and-true region that the two agree on, ranging from 0 for no overlap to 1 for a perfect match (mean IoU 0.992). 

For each new frame the pipeline first applies the same night gate and the same analysis-region mask used everywhere else (the mask also excludes a small, persistently misclassified palm-canopy patch), then runs the segmentation model and reads out, for every pixel inside the analysis region, which land-cover class it belongs to. This yields a per-frame count of beach, water, and background pixels and the land-cover map later used to place each detected person (Figure 1).
![Figure 1: Example segmentation output, masked frame, class map (beach/water/background), and the exclusion triangle.](figures/segmentation_example.jpg)

#### 2.2.2 Person detection

Person detections come from an object detector that draws a bounding box around each visible person. Each image is cut into three overlapping horizontal strips covering the lower part of the frame, and the detector is run on each strip separately with boxes from the overlapping strips merged so each person is counted once. Tiling serves two purposes. First, it improves recall on the tiny people far down the beach: running a strip through the detector at full input resolution effectively zooms in, so a person who occupies only a dozen pixels in the full frame becomes large enough to find. Second, it skips the top of the frame entirely: that region holds only ocean, sky, and a sliver of distant beach where people are too small to identify with any confidence, so detecting there would only add false positives. The detector is a YOLO26 'large' model with an added P2 detection head, a high-resolution layer that makes predictions at stride 4 instead of the standard minimum stride 8, specifically to catch very small objects (median person box roughly 13 px, with 47% under 12 px; Figure 2). The same night gate and analysis-region mask are applied as for the segmentation.

![Figure 2: Person-annotation size distribution in the tiled training set (equivalent square side). Nearly half of all boxes are under 12 px, motivating the P2 head.](figures/annotation_sizes.png)

We trained the detector on the 1,375 labeled images for a max of 300 epochs and stopped automatically at epoch 235. As is standard in Ultralytics training, the checkpoint kept is the one with the highest validation mAP50-95: mean Average Precision, the area under the precision-recall curve, averaged over ten box-overlap requirements from lenient (50% overlap) to strict (95%). That best checkpoint occurred at epoch 145 (thus, a patience of 90 epochs). What matters for interpretation is its accuracy on images it had never seen, reported here at the operating confidence threshold of 0.20. On the held-out test set (134 images containing 1,695 people), it found about 66% of the people present (recall, the fraction of real people recovered) and about 71% of the boxes it emitted were correct (precision, the fraction of detections that actually contain a person): roughly one person in three was missed and one box in four was spurious.

To quantify how the beach-specific training data contributes to the test results, we ran the identical tiled evaluation on off-the-shelf YOLO26 models of every size, using their pretrained COCO weights and scoring only their person detections. The result is unambiguous: the pretrained detectors' precision is high only because they emit few boxes and most of those are correct; the metric hides the real failure, which is that they miss roughly two out of three beachgoers. Their AP@50 (average precision when a box counts as correct if it overlaps a true person by at least half) is correspondingly poor, below 0.30 at every model size. Even the largest pretrained model (yolo26x, 59.0 million parameters, more than twenty times the size of the smallest) recovers only one third of the people in the test images, because a person that occupies a dozen pixels simply does not look like a COCO "person" to a model that has never seen one. Fine-tuning on beach imagery doubles recall at the same operating point and roughly doubles average precision (the full comparison is in Table 3).

Table 3: Person-detection metrics on the held-out beach test set for COCO-pretrained YOLO26 models of increasing size versus the beach-fine-tuned yolo26l-P2 model used for the corpus analysis.

| Model | Params | Weights | Precision | Recall | F1 | AP@50 |
|---|---|---|---|---|---|---|
| yolo26n | 2.6M | COCO pretrained | 0.771 | 0.197 | 0.313 | 0.178 |
| yolo26s | 10.0M | COCO pretrained | 0.765 | 0.275 | 0.405 | 0.247 |
| yolo26m | 21.9M | COCO pretrained | 0.744 | 0.309 | 0.436 | 0.269 |
| yolo26l | 26.3M | COCO pretrained | 0.746 | 0.311 | 0.439 | 0.275 |
| yolo26x | 59.0M | COCO pretrained | 0.747 | 0.331 | 0.458 | 0.296 |
| yolo26l-P2 (ours) | 25.7M | fine-tuned on beach tiles | 0.698 | 0.656 | 0.677 | 0.593 |

The baseline comparison was run on the current test-set export (1,679 labeled people; 16 fewer than the 1,695 in the original evaluation export, which accounts for the trivial difference between the 0.698/0.656 figures above and the 0.710/0.656 headline numbers). The pattern is the scientifically interesting part: precision stays roughly constant across pretrained sizes because the false positives are few either way, while recall climbs with model size and then doubles again with fine-tuning. Bigger generic models cannot close the gap; only domain data does.

A second comparison isolates the contribution of the P2 head itself, using a dedicated ablation pair trained on the same data with identical hyperparameters and differing only in detection head. The two runs were evaluated identically to each other (on the earlier 1,695-person test export):

Table 4: Ablation of the P2 (stride-4) detection head against the standard head, both trained on identical data with identical hyperparameters.

| Head | Precision | Recall | F1 | AP@50 |
|---|---|---|---|---|
| standard (P3+) | 0.659 | 0.607 | 0.632 | 0.531 |
| P2 (stride-4) | 0.697 | 0.604 | 0.647 | 0.541 |

The head contributes a modest gain of about 1.5 F1 points, and it comes almost entirely from precision: the stride-4 head produces fewer false positives at equal recall. Architecture and data therefore contribute at different scales. Fine-tuning on beach imagery roughly doubles recall and is the dominant effect; the P2 head adds a smaller precision-oriented improvement on top, and we adopt it as the detector used for the full-corpus analysis on that basis.

One caveat on comparability: the ablation pair and the checkpoint used for the corpus analysis are not the same training run. Both ablation runs used a fixed schedule of 150 epochs with early stopping disabled, an explicit AdamW optimizer, and a 3-epoch warmup, and were trained on a remote GPU node. The model that processed the January to October 2026 image stream was trained with a 300-epoch budget and patience of 90 (it stopped at epoch 235 with the best checkpoint at epoch 145), a 30-epoch warmup, an auto-selected optimizer, and a stronger augmentation stack that additionally included RandAugment and random erasing. The schedules and augmentation extras differ between the configurations, so the ablation F1 values should be read as head-to-head within the pair rather than against the corpus model's numbers in the first table.

For the full-corpus inference run the detector is applied to the three strips, and any duplicate boxes from overlapping strips are merged so each person is counted once (Figure 3). Each detection carries a confidence score, the model's estimated probability that its box contains a person (a value from 0 to 1). Following Ultralytics YOLO convention, a box is kept only when this score passes the detection-confidence threshold (Ultralytics' default is 0.25), which is set to 0.20 here for a more recall-oriented operating point. The detector is fed exactly the same masked images as the segmentation model, so the two outputs are based on identical input. Every detection is saved with its image name, confidence, and bounding-box coordinates.
![Figure 3: Example detection output on a masked frame, merged tiled person boxes on beach and waterline.](figures/detection_example.jpg)

#### 2.2.3 Zone assignment

Each box is assigned a zone by the segmentation class at its foot point, the bottom-center pixel of the box, i.e. where the person physically stands. The zone assigned to each person follows the rule in Table 5.

Table 5: Zone-assignment rule: the segmentation class at each box's foot point determines the zone its person is counted in.

| Land cover at the person's feet | Zone counted |
|---|---|
| Beach (class 2) | On the beach |
| Water (class 3) | In the water |
| Background / palm canopy (class 0 / 1) | Other (boardwalk, pool deck, or outside the analysis region) |

The fused output carries one row per analyzed (non-night) frame: counts per zone, totals, and parsed UTC/local timestamps.

#### 2.2.4 Derived metrics

Three derived metrics support the analysis. Beach area per capita is the beach-class pixel area divided by the number of beach-zone people; it is reported primarily in image units (px² per person), which is exact, while absolute square meters use an anchored effective scale of 0.0138 m²/px derived from three hand-measured map polygons matched to quantiles of segmented beach pixel area (Section 3.5 and Limitations). Occupancy curves are the per-frame, hourly, and daily aggregates of the beach, water, and other counts. The weather response joins each frame to the nearest 5-minute HCDP observation within 10 minutes and bins occupancy against temperature, solar radiation, humidity, wind, and rain.

## 3. Results

### 3.1 Pipeline output summary

Running the pipeline over the full record yields the summary in Table 6; counts are reported as instantaneous occupancy (people present at each 15-minute sampling instant) rather than visitor throughput.

Table 6: Pipeline output over the analyzed record. Counts are instantaneous occupancy at each 15-minute sampling instant, not visitor throughput.

| Quantity | Value |
|---|---|
| Day frames analyzed | 10,815 |
| Person detections (confidence ≥ 0.20) | 254,133 analyzed |
| Mean / median / max people per frame | 23.5 / 20 / 118 |
| Frames with zero detections | 485 (4.5%) |
| People by zone: beach / water / other (% of all detections) | 57.5% / 36.0% / 6.5% |
| Segmented beach area (mean % of ROI pixels) | 29.8% (median 29.6; range 6.4–47.5) |
| Segmented water area (mean % of ROI pixels) | 69.9% (median 70.1; range 52.2–93.2) |

Low beach-area outliers correspond to storm-surge days (mid-March and early October events), where visible sand shrinks toward about 6%. Per-frame occupancy spans a wide range across the 10,815 analyzed day frames, from empty frames up to 118 people in a single frame, with a median of 20 (Figure 4).

![Figure 4: Distribution of total people per frame across the 10,815 analyzed day frames (median 20, max 118).](figures/occupancy_distribution.png)

The confidence score is the model's own estimate of how sure it is that a box really contains a person: a score of 0.2 means barely sure enough to count (the cutoff chosen here) and 0.9 means nearly certain. Two features of the distribution curve (Figure 5) stand out. First, most boxes sit well above the cutoff, peaking around 0.85. Thus, the detector is most often quite sure of its predictions. Second, almost no box exceeds 0.9, which is expected for this scene. Most people in view are only a dozen pixels tall, and a handful of pixels can never look as unambiguous as a person filling the frame. The difficulty of detecting those tiny, distant people is evident in the broad shoulder of low-confidence boxes. About half of all counted people score below 0.6, which is the area where the hard-to-see people and the false positives live.

![Figure 5: Detection-confidence distribution over the 254,133 analyzed boxes at the 0.20 detection threshold.](figures/det_conf_hist.png)

### 3.2 Temporal usage patterns

Averaging occupancy by local hour shows a midday peak. Total people peak near 13:00 (about 40 per frame), beach occupancy peaks around noon, and water occupancy peaks later, around 14:00 (Figure 6), consistent with visitors moving from sand to sea as the afternoon warms. Seasonally, mean daily occupancy is highest in midsummer and lowest in early autumn, about 29 people per frame in July versus about 16 in September (Figure 7); the busiest single days fall in early April (April 5, about 49 people per frame), and occupancy collapses during storm events, which appear as dark stripes in the day-by-hour record; the quietest day, March 13 (about 1.4 people per frame), is the mid-March storm that also drives the lowest beach-area values (Figure 8).

![Figure 6: Mean occupancy by hour of day, by zone (daylight frames only).](figures/diurnal_profile.png)

![Figure 7: Daily mean occupancy stacked by zone across the full record.](figures/daily_occupancy.png)

![Figure 8: Mean people per frame by day and local hour. The bright midday band and seasonal variation are visible; storm days appear as dark stripes.](figures/occupancy_heatmap.png)

### 3.3 Beach hotspots by time of day

Where on the beach people concentrate can be mapped over the whole record: for each time-of-day bin, every analyzed detection contributes its full bounding box to a spatial density map overlaid on a representative frame (Figure 9). Each box carries the same total weight regardless of size, spread evenly over its extent, so that nearby people, whose boxes are large, do not dominate the small distant ones. Because a box spans the whole body rather than the point where the person stands, density is smeared along the vertical (head-to-toe) direction in image space. Two choices shape how these maps should be read. First, the density inherits the detector's error profile (Section 2.2.2): the maps show where *detected* people concentrate, and because the detector misses roughly a third of people (disproportionately the smallest, farthest ones), absolute hotspot intensity is biased low. The maps therefore support relative spatial claims (where people tend to be) rather than absolute ones (how many). Second, the photograph behind each panel is illustrative, not data: it is a frame from the same time bin chosen for visualization purposes (bright sun and occupancy near the bin's median), while the density itself aggregates every frame in the bin.

Morning use is scattered diffusely across the beach and shallow water at low overall intensity, and the catamaran boarding point at the far end of the view is the only sharp hotspot. Through midday and afternoon, detections concentrate into a dense band along the waterline and shore-break, and the balance shifts seaward: the water share of zoned occupancy rises from 32% in the morning to 44% at midday and afternoon. In the evening the pattern reverses: water use collapses (water share down to 23%) while occupancy on the sand rebounds, from 9.6 people per frame at 17:00 to 12.0 at 18:00, with beachgoers gathered on the sand of this west-facing beach as the sun sets over the water and heavy evening use of the beachfront walkway.

Two features of the maps deserve explanation. The catamaran hotspot is the one constant across all four panels: tour boats beach directly on the sand there to load passengers, so the dense core is the boarding queue. Because the blob extends out over the water, the detector is plainly also counting passengers already aboard the boat. And being at the far end of the frame, this crowd is heavily compressed by perspective, so it is spread over considerably more real beach than the compact blob suggests. The bright linear features along the back of the beach (bottom right of the hotspots) are not beachgoers at all: they are pedestrians on the beachfront walkway, which sits behind the sand but overlaps it in image space because of the camera's low viewing angle, so people walking there appear on top of beach-classified pixels (consistent with the zoning caveat in the Limitations).

![Figure 9: Person-detection density by time of day (local), whole-box heatmaps over representative frames. Panels: morning 05:00–12:00 (80,173 detections, 4,448 frames), midday 12:00–15:00 (95,066; 2,387), afternoon 15:00–18:00 (60,915; 2,416), evening 18:00–20:00 (17,979; 1,079).](figures/hotspots_by_time_of_day.png)


### 3.4 Weather and occupancy

All 10,815 day frames join to 5-min HCDP observations (nearest within 10 min). Air temperature at Lahaina WTP ranged from 16.6 to 32.2 °C. Correlations with per-frame counts are given in Table 7 (n = 10,815):
Table 7: Pearson correlation coefficients between per-frame people counts and weather covariates, by zone (n = 10,815 day frames).

| Covariate | Beach | Water | Total |
|---|---|---|---|
| Incoming solar radiation | +0.51 | +0.53 | +0.59 |
| Air temperature | +0.26 | +0.49 | +0.42 |
| Relative humidity | −0.35 | −0.39 | −0.43 |
| Wind speed | −0.07 | −0.01 | −0.05 |

Relative humidity is the strongest suppressive covariate, and much of what looks like a rainfall effect is really humidity. Even among completely dry frames, occupancy falls monotonically with humidity, from 34 people per frame below 60% RH to 13 above 90% (r = −0.40 within dry frames), though part of this reflects the loss of sunshine that accompanies humid conditions (r(RH, solar) = −0.54). Rain sits at the extreme end of the humidity distribution: rainy frames average 93% RH versus 70% on dry frames. Comparing per-frame occupancy across all analyzed day frames, 269 frames (2.5%) coincide with measurable rain (>0.05 mm per 5 min); their mean occupancy is 4.9 people per frame versus 24.0 on the remaining dry frames, a 79% reduction (beach −83%, water −76%). Much of this deficit is explained by humidity alone, since dry frames above 85% RH already average only 13.7 people per frame, but rain suppresses further within the same humidity band (3.7 versus 13.7 people per frame at RH above 85%). These are raw frame-level means: rainy frames cluster into 42 distinct days, and rain arrives together with the storm conditions (swells, surge) that independently empty the beach, so the comparison describes an association rather than isolating rain's effect. The suppression is asymmetric across zones: beach counts collapse to about a sixth of their dry mean (from 13.8 to 2.3 people/frame) while water counts fall only to about a quarter (from 8.6 to 2.1), so the water:beach ratio rises from 0.62 on dry frames to 0.89 in the rain: the die-hards who show up during rain preferentially go into the water rather than sit on the sand. Within rainy frames, heavier rain suppresses further only weakly (r(rain intensity, total) = −0.17): any detectable rain already empties the beach. The temperature association persists in rain (r = +0.38 within rainy frames), while humidity and wind are negative (RH −0.41, wind −0.24). Binned means show water use rising monotonically from about 1 person at 18–19 °C to about 17 at 29–32 °C, while beach occupancy saturates in the mid-20s and declines slightly at the hottest bins:

Table 8: Mean people per frame by zone within air-temperature bins.

| Air temperature (°C) | Beach | Water | Total |
|---|---|---|---|
| 17–18 | 2.2 | 0.5 | 3.4 |
| 21–22 | 5.8 | 1.6 | 8.5 |
| 24–25 | 16.8 | 6.7 | 25.1 |
| 27–28 | 15.0 | 13.5 | 30.3 |
| 29–30 | 15.3 | 16.8 | 33.9 |
| 31–32 | 17.3 | 17.3 | 36.1 |

These correlations come with a caveat: solar radiation and air temperature are themselves correlated (r = 0.56) and both follow the same midday-peaking daily cycle as occupancy, so neither marginal value isolates a behavioral driver. Controlling for solar radiation, the temperature association with beach occupancy essentially vanishes (partial r = −0.04) while the solar-radiation association persists (partial r = 0.46); for water occupancy both associations survive at reduced strength (partial r = 0.27 for temperature, 0.36 for solar radiation). The shape of the response is clearer than its attribution: water use rises monotonically with temperature to about 30 °C while beach occupancy saturates in the mid-20s °C (Figure 10), and individual frames scatter widely around that same monotone trend (Figure 11). RH is negatively associated (−0.4), consistent with rain and high-humidity days suppressing beach use (Figure 12).
![Figure 10: Binned mean occupancy vs. air temperature, water usage rises monotonically while beach occupancy saturates.](figures/temp_response.png)

![Figure 11: Per-frame water occupancy vs. air temperature (log-density hexbin; red = binned mean).](figures/temp_water_scatter.png)

![Figure 12: Occupancy vs. incoming solar radiation, relative humidity, rainfall, and wind speed.](figures/weather_other.png)

### 3.5 Beach area per person

Mean visible beach area is about 187 k px (29.8% of the roughly 628 k-px ROI). Converting to real area is approximated with an anchored effective scale: three hand-measured Google Maps polygons of the visible sand at high / mid / low waterlines (1,779 / 2,820 / 3,387 m²) were matched to the p10 / p50 / p90 quantiles of the segmented beach pixel area, giving per-anchor scales 0.0142 / 0.0148 / 0.0129 m²/px; pooled k = 0.0138 m²/px (a spread of around ±7% across anchors, which also absorbs perspective foreshortening on average). This yields mean visible beach of about 2,590 m² and a crowding distribution with median roughly 200 m²/person, p10 around 84 on crowded frames, and p90 near 1,000 on empty ones (Figure 13). The image-space metric (px²/person) remains calibration-free. The visible sand fraction (percent of the analysis region) drifts seasonally and contracts sharply during storms (Figure 14).

![Figure 13: Beach area per capita, distribution and daily median over the record.](figures/beach_area_per_person.png)

![Figure 14: Visible sand fraction (% of ROI) over time; seasonal and storm-driven contraction of usable beach.](figures/beach_area_trend.png)

### 3.6 Occupancy during Brown Water Advisories

Hawaii DOH Clean Water Branch issues Brown Water Advisories (BWA) when storm runoff renders coastal water unsafe. In 2026, two island-wide Maui advisories covered Kāʻanapali: Mar 16–Apr 2 and Aug 15–24 (28 advisory days); the year's other named stretches (Hanakaoʻo, Wahikuli, Lahaina, Kihei, north shore) lie outside the camera view.

Water occupancy is compared at the day level (15-minute frames are heavily autocorrelated) against non-advisory days in the same calendar month, expressed as a ratio with a day-level bootstrap 95% confidence interval; days contributing fewer than 10 frames are dropped. There is no detectable deterrence. Mean water occupancy was 7.0 people per frame on advisory days versus 7.5 on same-month baseline days (30 versus 56 days), a ratio of 0.94 with 95% CI [0.74–1.18]. Per advisory, the ratios are 0.86 for the March–April event and 1.00 for the August event (Figure 15).

Two formal tests agree, and each p-value answers the same question: *if advisory days were actually no different from ordinary days in the same months, how often would random chance produce a gap at least this big?* A Mann–Whitney U test answers it for the rank ordering of the day-level means: 97% of the time, pure chance would produce a larger separation between the two groups than the one actually observed (p = 0.97). A permutation test answers it directly for the ratio: reshuffling the advisory label across all 86 days 20,000 times and recounting the ratio each time, 64% of the reshuffled ratios are further from 1 than the observed 0.94 (p = 0.64). Both sit far above the conventional 0.05 cutoff, though with only 30 advisory days the tests cannot rule out a small effect either.

Visitors, in other words, kept entering the water during posted brown-water advisories at statistically unchanged rates. This is descriptive, not causal: BWAs are issued *because* of the runoff-generating weather that independently suppresses beach use, so the baseline days themselves differ in weather mix; if anything, the comparison is conservative for deterrence. Awareness and behavioral effects cannot be separated from weather without survey data.

![Figure 15: Daily water occupancy with the two 2026 island-wide BWA windows shaded; mean occupancy on advisory vs same-month days.](figures/bwa_occupancy.png)

### 3.7 Occupancy and island-wide visitor volume

Monthly visitor statistics published by the Hawaii Department of Business, Economic Development & Tourism (DBEDT) provide an external reference for the occupancy record. The relevant measure is the average daily census, the mean number of visitors present on Maui island on any day of the month, a stock measure directly comparable to per-frame occupancy. The two records overlap for January–September 2026, and monthly means join for seven of these months. Two are excluded: January, because only its final five days are sampled, and May, because only 9 of its 31 days were captured (in two clusters around a 14-day mid-month outage), too sparse for a representative monthly mean:

Table 9: Monthly mean occupancy against the Maui island average daily visitor census, with May and January excluded (see text). The final column is the mean number of people visible in a frame scaled to each 1,000 visitors present on the island, which we use as an index of beach-going intensity that is independent of how many tourists are on Maui.

| Month | Mean people per frame | Visitor census | Beach use per 1,000 visitors |
|---|---|---|---|
| February | 25.6 | 63,300 | 0.40 |
| March | 22.8 | 53,739 | 0.42 |
| April | 25.3 | 47,858 | 0.53 |
| June | 25.3 | 49,596 | 0.51 |
| July | 29.9 | 51,223 | 0.58 |
| August | 19.8 | 40,885 | 0.48 |
| September | 15.9 | 41,145 | 0.39 |

People on the sand scale strongly with how many visitors are on the island, while people in the water do not correlate with visitor volume at all (Table 10). Tourism volume is itself seasonal in the opposite direction from temperature: the census is highest in the cool winter months and lowest in late summer. Per visitor present, water use rises with temperature while sand use falls; total beach use per visitor is only weakly temperature-dependent. Beach use per visitor varies seasonally, highest in July and April (0.58 and 0.53) and lowest in the winter and autumn months (0.39–0.42).

Table 10: Pearson correlations among monthly mean occupancy, the island visitor census, and mean air temperature (n = 7 monthly pairs, February–September 2026, excluding May). Per-visitor quantities divide zoned occupancy by the census.

| Quantity pair | r |
|---|---|
| Beach (sand) occupancy vs. visitor census | +0.88 |
| Water occupancy vs. visitor census | −0.05 |
| Total occupancy vs. visitor census | +0.62 |
| Visitor census vs. air temperature | −0.81 |
| Water use per visitor vs. air temperature | +0.59 |
| Sand use per visitor vs. air temperature | −0.72 |
| Total use per visitor vs. air temperature | +0.27 |

Notably, April (the month of the busiest beach days in the record) had the lowest visitor census of any month from January to July (47.9 thousand versus 65.1 thousand in January). The included months are each sampled on at least 83% of days with gaps of at most two days. These are monthly aggregates of an island-wide measure compared against a single 150 m beach segment, and residents do not appear in the census, so the correlations are descriptive rather than causal.

## 4. Discussion

The system works because the hard problems were simplified honestly. Night filtering exploits the IR camera's exact zero-saturation signature rather than brightness thresholds that discard storm frames. Segmentation is dense by construction, so every pixel in the analysis region receives a land-cover label and area statistics carry no coverage gaps. Both models consume identical masked inputs, so the fusion step's only assumption is the foot-point heuristic.

Detection accuracy is the binding constraint. At a detection confidence of 0.20, the merged test evaluation gives precision 0.71 / recall 0.66. Imperfect as this is, it is far beyond anything available off the shelf: even the largest COCO-pretrained detector recovers only one in three beachgoers in this scene, so domain-specific training roughly doubles the recall at comparable precision (Table 3). Counts are useful for relative analytics and time series but carry multiplicative error: roughly one in three people missed and one in four boxes spurious. For trend analysis this is acceptable; for absolute occupancy claims it argues for a recall-oriented confidence sweep or additional labeled frames.

The occupancy record separates two behavioral phenomena that a single headcount would collapse. The crowd on the sand is a visitor-volume phenomenon: it scales with how many tourists are on the island and peaks around midday. The crowd in the water is a weather phenomenon: it is essentially uncorrelated with visitor volume yet rises monotonically with temperature and sunshine. Because per-visitor water use still rises with temperature (r = +0.59), that relationship is behavioral rather than a consequence of who happens to be on the island. Warmth does not draw additional crowds to the beach so much as redistribute them: total beach use per visitor is only weakly temperature-dependent, and per-visitor sand use actually declines with temperature (r = −0.72) over the same range in which water use rises. The same population appears to shift from sand to sea as conditions warm, consistent with the asymmetric response to rain, in which sand counts collapse while water counts merely decline, and with the diurnal migration of occupancy from sand toward water across the afternoon.

When the beach is fullest is therefore not when the island is fullest. Island tourism peaks in the cool winter months, but beach use per visitor is lowest then and highest in July and April. The busiest beach days of the record fell in early April, one of the lightest tourism months of the spring: intense spring-break beach use reflects how the visitors who are present behave, not how many there are. For coastal management this distinction is practical, not academic. The crowding that matters for per-capita beach area, wildlife disturbance, and facility load peaks in summer, months after the visitor-volume maximum has passed; basing seasonal management staffing on arrival statistics alone would mis-time both.

One caution applies to the temperature–occupancy response itself. Because visitor volume and temperature are strongly anti-correlated at the monthly level (r = −0.81), part of the saturation of beach occupancy at the highest temperatures may reflect the smaller visitor base of the hot months rather than behavior at fixed population. The water-occupancy rise is immune to this concern precisely because it survives per visitor present. A second caution concerns the brown-water-advisory result: the absence of detectable deterrence means either that awareness of advisories among beachgoers is low or that the perceived risk does not outweigh the cost of forgoing the water. The occupancy record cannot distinguish the two; that distinction requires survey data, and it matters because the interventions differ.

With no fieldwork at all, the pipeline produces a crowding proxy in real time, a beach-versus-water allocation that most counts collapse into a single headcount, and weather-conditioned usage. These are exactly the quantities a continuous occupancy study needs, at a density (roughly 40 usable frames per day) that survey teams cannot match. We deliberately do not estimate beach carrying capacity as the management literature defines it, an acceptable level of use judged by visitor experience, which requires survey input (De Ruyck et al., 1997; Schlacher et al., 2008); we provide the objective occupancy side of that assessment: the continuous counts and densities against which acceptability could later be evaluated.

## 5. Limitations

1. Uncalibrated geometry. The m² scale is a frame-averaged effective
value anchored to three hand-measured map polygons (anchor spread around ±7%); perspective foreshortening means the error varies by position, and absolute accuracy is plausibly ±30%. A four-point homography from surveyed ground control would give true per-pixel areas.
2. Foot-point zoning misclassifies people wading at the swash boundary
(feet in water, body on sand) and boardwalk pedestrians whose feet are cropped. Class-1 canopy pixels are folded into supervised classes by the ignore-index training setting.
3. Conf threshold 0.20 maximizes count sensitivity at some precision cost;
no per-zone confidence sweep has been done yet.
4. Labels are narrow in time. Segmentation labels cover only Nov 15–23,
2025, yet the model holds up across the full 8.7-month deployment, which is itself evidence of robustness; detection webcam labels run Sep 2025–Mar
   2026. Any future annotation round should evaluate on held-out days,
not frames (adjacent frames leak).
5. Autocorrelation. 15-min frames are far from independent; correlations
reported are descriptive, not significance-tested.
6. Weather station placement. Lahaina WTP (station 0131, 244 m elevation)
is roughly 4 km inland and likely runs warmer/drier than the beach.
7. Livestream outages. The stream went down repeatedly, leaving capture gaps of hours up to roughly two weeks.
8. Single camera, single beach. Detection count ≠ people density per
shoreline meter; occlusion and perspective compression bias counts at the far end of the view.
9. Point-in-time sampling. Each 15-minute frame is a single snapshot, so the record undercounts people present only between captures and overcounts those who remain in view across several frames; the figures describe occupancy per sampling instant, not total beach visits.

## 6. Conclusion and future work

Two commodity models over one fixed webcam already deliver the core measurements of continuous beach-use monitoring: who is on the sand, who is in the water, how much beach there is, and how all three respond to time and temperature. The immediate next steps are (i) homography calibration for true m², (ii) a confidence-sweep/bias correction on person counts, (iii) a second annotation round on hard/seasonal frames, and (iv) significance-aware time series models (e.g., block bootstrap over days) before publishing usage elasticities. An interactive web dashboard built on these results already exists for deployment.

## References

Akyon, F. C., Altinuc, S. O., & Temizel, A. (2022). Slicing Aided Hyper Inference and fine-tuning for small object detection. 2022 IEEE International Conference on Image Processing (ICIP) (pp. 966–970). IEEE. https://doi.org/10.1109/ICIP46576.2022.9897990 Arnold, B. F., Wade, T. J., Benjamin-Chung, J., Schiff, K. C., Griffith, J. F., Dufour, A. P., Weisberg, S. B., & Colford, J. M. (2016). Acute Gastroenteritis and Recreational Water: Highest Burden Among Young US Children. American Journal of Public Health, 106(9), 1690–1697. https://doi.org/10.2105/AJPH.2016.303279 Balouin, Y., Rey-Valette, H., & Picand, P.-A. (2014). Automatic assessment and analysis of beach attendance using video images at the Lido of Sète beach, France. Ocean & Coastal Management, 102, 114–122. https://doi.org/10.1016/j.ocecoaman.2014.09.006 Boak, E., & Turner, I. (2005). Shoreline Definition and Detection: A Review. Journal of Coastal Research, 21(4), 688–703. https://doi.org/10.2112/03-0071.1 Dumitriu, A., Tatui, F., Miron, F., Ionescu, R. T., & Timofte, R. (2023). Rip Current Segmentation: A Novel Benchmark and YOLOv8 Baseline Results. 2023 IEEE/CVF Conference on Computer Vision and Pattern Recognition Workshops (CVPRW) (pp. 1261–1271). IEEE. https://doi.org/10.1109/CVPRW59228.2023.00133 De Ruyck, M. C., Soares, A. G., & McLachlan, A. (1997). Social Carrying Capacity as a Management Tool for Sandy Beaches. Journal of Coastal Research, 13(3), 822–830.

Epelde, I., Liria, P., Santiago, I., Garnier, R., Uriarte, A., Picón, A., Galdrán, A., Arteche, J. A., Lago, A., Corera, Z., Puga, I., Andueza, J. L., & Lopez, G. (2021). Beach carrying capacity management under Covid-19 era on the Basque Coast by means of automated coastal videometry. Ocean & Coastal Management, 208, 105588. https://doi.org/10.1016/j.ocecoaman.2021.105588 Jocher, G., Qiu, J., Liu, M., Lyu, S., Akyon, F. C., & Kalfaoglu, M. E. (2026). Ultralytics YOLO26: Unified Real-Time End-to-End Vision Models. arXiv:2606.03748 [cs.CV]. https://doi.org/10.48550/arXiv.2606.03748 Johnston-González, R., Adarraga, E., Coca, O., Correa, M., de la Hoz, E., Legarda, G., Navarro, J., Ramírez, M., Rozo, A., & Ricaurte-Villota, C. (2024). Artificial intelligence for beach monitoring: An experimental study of beach attendance at El Rodadero, Colombia. Ocean & Coastal Management, 253. https://doi.org/10.1016/j.ocecoaman.2024.107159 Kammler, M., & Schernewski, G. (2004). Spatial and temporal analysis of beach tourism using webcam and aerial photographs. In G. Schernewski & N. Löser (Eds.), Managing the Baltic Sea: BaltCoast 2004 – Conference Proceedings (Coastline Reports, Vol. 2, pp. 121–128). EUCC – The Coastal Union.

Kim, J., Kim, J., Kim, T., Huh, D., & Caires, S. (2020). Wave-Tracking in the Surf Zone Using Coastal Video Imagery with Deep Neural Networks. Atmosphere, 11(3), 304. https://doi.org/10.3390/atmos11030304 Lansu, E. M., Reijers, V. C., Höfer, S., Luijendijk, A., Rietkerk, M., Wassen, M. J., Lammerts, E. J., & van der Heide, T. (2024). A global analysis of how human infrastructure squeezes sandy coasts. Nature Communications, 15, 432. https://doi.org/10.1038/s41467-023-44659-0 Lin, T.-Y., Maire, M., Belongie, S., Bourdev, L., Girshick, R., Hays, J., Perona, P., Ramanan, D., Dollár, P., & Zitnick, C. L. (2014). Microsoft COCO: Common objects in context. arXiv:1405.0312 [cs.CV]. https://doi.org/10.48550/arXiv.1405.0312 Lin, T.-Y., Dollár, P., Girshick, R., He, K., Hariharan, B., & Belongie, S. (2017). Feature Pyramid Networks for Object Detection. arXiv:1612.03144 [cs.CV]. https://doi.org/10.48550/arXiv.1612.03144 Lippmann, T., & Holman, R. (1989). Quantification of Sand Bar Morphology: A Video Technique Based on Wave Dissipation. Journal of Geophysical Research: Oceans, 94. https://doi.org/10.1029/JC094iC01p00995 Maji, D., Nagori, S., Mathew, M., & Poddar, D. (2022). YOLO-Pose: Enhancing YOLO for multi person pose estimation using object keypoint similarity loss. arXiv:2207.11883 [cs.CV]. https://doi.org/10.48550/arXiv.2207.11883 Martínez, M. L., Intralawan, A., Vázquez, G., Pérez-Maqueo, O., Sutton, P., & Landgrave, R. (2007). The coasts of our world: Ecological, economic and social importance. Ecological Economics, 63(2), 254–272. https://doi.org/10.1016/j.ecolecon.2005.11.008 Morgan, R., Gatell, E., Junyent, R., Micallef, A., Özhan, E., & Williams, A. (2000). An improved user-based beach climate index. Journal of Coastal Conservation, 6, 41–50. https://doi.org/10.1007/BF02730466 Muzammul, M., & Li, X. (2025). Comprehensive review of deep learning-based tiny object detection: Challenges, strategies, and future directions. Knowledge and Information Systems. https://doi.org/10.1007/s10115-025-02375-9 Nautiyal, R., & Deshmukh, M. (2026). Tiny object detection: An in-depth survey of techniques, challenges, and future directions. Digital Signal Processing. https://doi.org/10.1016/j.dsp.2026.105995 Nienaber, A.-M., & Imrie-Kuzu, D. (2025). Transformative Change in Coastal Biodiversity Conservation: A Systematic Literature Review of Governance, Social–Ecological, and Cultural Pathways. Sustainability, 17(24), 11186. https://doi.org/10.3390/su172411186 Pathak, A., van Beynen, P. E., Akiwumi, F. A., & Lindeman, K. C. (2021). Impacts of climate change on the tourism sector of a Small Island Developing State: A case study for the Bahamas. Environmental Development, 37, 100556. https://doi.org/10.1016/j.envdev.2020.100556 Provost, E. J., Butcher, P. A., Colefax, A. P., Coleman, M. A., Curley, B. G., & Kelaher, B. P. (2019). Using drones to quantify beach users across a range of environmental conditions. Journal of Coastal Conservation, 23(3), 633–642. https://doi.org/10.1007/s11852-019-00694-y Reimann, L., Vafeidis, A. T., & Honsel, L. E. (2023). Population development as a driver of coastal risk: Current trends and future pathways. Cambridge Prisms: Coastal Futures, 1, e14. https://doi.org/10.1017/cft.2023.3 Roig-Munar, F. X., Martín-Prieto, J. A., Rodríguez-Perea, A., Pons, G. X., Gelabert, B., & Mir-Gual, M. (2012). Risk Assessment of Beach–Dune System Erosion: Beach Management Impacts on the Balearic Islands. Journal of Coastal Research, 28(5), 1488–1499. https://doi.org/10.2112/jcoastres-d-11-00187.1 Schlacher, T. A., Schoeman, D. S., Dugan, J. M., Lastra, M. J., Jones, A. P., Scapini, F. L., & McLachlan, A. (2008). Sandy beach ecosystems: Key features, sampling issues, management challenges and climate change impacts. Marine Ecology, 29(Suppl. 1), 70–90. https://doi.org/10.1111/j.1439-0485.2007.00204.x Silva, R., Martínez, M. L., Tussenbroek, B. I., Guzmán-Rodríguez, L. O., Mendoza, E., & López-Portillo, J. (2020). A framework to manage coastal squeeze. Sustainability, 12(24), 10610. https://doi.org/10.3390/su122410610 Sempere-Tortosa, M., Toledo, I., Marcos-Jorquera, D., Carbonell, D., Gilart-Iglesias, V., & Aragonés, L. (2024). A new occupancy index model based on artificial vision for enhancing beach management. Journal of Environmental Management, 370, 122675. https://doi.org/10.1016/j.jenvman.2024.122675 Xie, E., Wang, W., Yu, Z., Anandkumar, A., Alvarez, J. M., & Luo, P. (2021). SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers. arXiv:2105.15203 [cs.CV]. https://doi.org/10.48550/arXiv.2105.15203 Xu, M., Bai, Y., & Ghanem, B. (2019). Missing Labels in Object Detection. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Workshops. https://openaccess.thecvf.com/content_CVPRW_2019/html/Weakly_Supervised_Learning_for_RealWorld_Computer_Vision_Applications/Xu_Missing_Labels_in_Object_Detection_CVPRW_2019_paper.html Yu, X., Gong, Y., Jiang, N., Ye, Q., & Han, Z. (2019). Scale Match for Tiny Person Detection. arXiv:1912.10664 [cs.CV]. https://doi.org/10.48550/arXiv.1912.10664 Zou, Z., Chen, K., Shi, Z., Guo, Y., & Ye, J. P. (2023). Object Detection in 20 Years: A Survey. Proceedings of the IEEE, 111(3), 257–276. https://doi.org/10.1109/JPROC.2023.3238524
