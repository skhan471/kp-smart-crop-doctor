# PlantDoc-Dataset Training Curation & Leakage Audit

- **Curated Output Manifest:** `C:\Users\DELL\Downloads\kp-smart-crop-doctor\data\splits\plantdoc_train_curated.csv`
- **Held-Out `PlantDoc test/` Reference Pool Hashed:** `236` images (`data/external_plantdoc/test/` kept 100% untouched)
- **dHash Leakage / Deduplication Cutoff:** Hamming distance `<= 6`
- **Total Overlapping Raw `train/` Images:** `800`
- **Total Curated Kept:** **`639`**
- **Total Excluded:** **`161`**

## Per-Class Before vs. After Curation Counts

| PlantDoc Folder | Mapped Target Class | Raw | Kept | Excluded | Contradiction | Quality | Cross-Split `test/` dHash | Intra-Train Dup | Corrupt |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Apple Scab Leaf` | `Apple___Apple_scab` | 83 | **79** | 4 | 0 | 3 | 0 | 1 | 0 |
| `Apple leaf` | `Apple___healthy` | 82 | **29** | 53 | 1 | 51 | 0 | 1 | 0 |
| `Apple rust leaf` | `Apple___Cedar_apple_rust` | 79 | **73** | 6 | 3 | 2 | 0 | 1 | 0 |
| `Corn Gray leaf spot` | `Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot` | 64 | **61** | 3 | 1 | 0 | 2 | 0 | 0 |
| `Corn leaf blight` | `Corn_(maize)___Northern_Leaf_Blight` | 180 | **145** | 35 | 28 | 1 | 1 | 5 | 0 |
| `Corn rust leaf` | `Corn_(maize)___Common_rust_` | 106 | **72** | 34 | 33 | 0 | 0 | 1 | 0 |
| `Potato leaf early blight` | `Potato___Early_blight` | 109 | **91** | 18 | 16 | 0 | 2 | 0 | 0 |
| `Potato leaf late blight` | `Potato___Late_blight` | 97 | **89** | 8 | 3 | 1 | 1 | 3 | 0 |

## Complete Excluded Image Audit Log

| Folder | Current Filename | Upstream Original Name | Category | Reason |
|---|---|---|---|---|
| `Apple Scab Leaf` | `apple_scab_b4fa78733edd.jpg` | `apple_scab.jpg` | `excluded_quality` | quality_gate=overexposed (size=300x360, bright=219.75) |
| `Apple Scab Leaf` | `applescab_6cc55ab792d4.jpg` | `applescab.jpg` | `excluded_intra_train_dup` | Intra-train near-duplicate of 'train/Apple Scab Leaf/Apple-Scab1_6a83974f717d.jpg' (dHash Hamming=1) |
| `Apple Scab Leaf` | `scab_on_leaf_a4f060922618.jpg` | `scab_on_leaf.jpg` | `excluded_quality` | quality_gate=too_small (size=119x200, bright=119.64) |
| `Apple Scab Leaf` | `seriously-unwell-apple-tree-fruit-brown-and-split-yellow-spots-on-leaves-scab-P6_8298f7e65919.jpg` | `seriously-unwell-apple-tree-fruit-brown-and-split-yellow-spots-on-leaves-scab-P67H27.jpg` | `excluded_quality` | quality_gate=overexposed (size=1300x1203, bright=205.07) |
| `Apple leaf` | `4633813-sweet-apple-with-leaf_607693253cbb.jpg` | `4633813-sweet-apple-with-leaf.jpg` | `excluded_quality` | quality_gate=overexposed (size=800x640, bright=196.46) |
| `Apple leaf` | `apple-tree-branch-green-leaves-fresh-isolated-white-background-33032922_5ff0e215d3fd.jpg` | `apple-tree-branch-green-leaves-fresh-isolated-white-background-33032922.jpg` | `excluded_quality` | quality_gate=overexposed (size=966x1300, bright=211.59) |
| `Apple leaf` | `apple-tree-branch-green-leaves-fresh-isolated-white-background-33032924_55ac7eb5e090.jpg` | `apple-tree-branch-green-leaves-fresh-isolated-white-background-33032924.jpg` | `excluded_quality` | quality_gate=overexposed (size=1300x957, bright=187.95) |
| `Apple leaf` | `closeup-red-apple-fruit-leaf-isolated-white-background-57605895_037065e2c5aa.jpg` | `closeup-red-apple-fruit-leaf-isolated-white-background-57605895.jpg` | `excluded_quality` | quality_gate=overexposed (size=1300x1390, bright=179.7) |
| `Apple leaf` | `depositphotos_27383223-stock-photo-apple-leaves_c38d68004b81.jpg` | `depositphotos_27383223-stock-photo-apple-leaves.jpg` | `excluded_quality` | quality_gate=overexposed (size=1024x1024, bright=208.72) |
| `Apple leaf` | `depositphotos_30057617-Green-leaf-of-apple-tree_d51388fb42fe.jpg` | `depositphotos_30057617-Green-leaf-of-apple-tree.jpg` | `excluded_quality` | quality_gate=overexposed (size=682x1023, bright=182.75) |
| `Apple leaf` | `depositphotos_4505396-Green-apple-leaf_b85b047d994a.jpg` | `depositphotos_4505396-Green-apple-leaf.jpg` | `excluded_quality` | quality_gate=overexposed (size=1023x682, bright=196.01) |
| `Apple leaf` | `depositphotos_45748597-stock-photo-ripe-apple-with-leaf_bb514cf466b3.jpg` | `depositphotos_45748597-stock-photo-ripe-apple-with-leaf.jpg` | `excluded_quality` | quality_gate=overexposed (size=1016x1023, bright=194.05) |
| `Apple leaf` | `depositphotos_56066889-stock-photo-apple-with-leaf_f7eeff4a3567.jpg` | `depositphotos_56066889-stock-photo-apple-with-leaf.jpg` | `excluded_quality` | quality_gate=overexposed (size=447x450, bright=206.7) |
| `Apple leaf` | `depositphotos_6657863-stock-photo-single-red-apple-with-leaf_a605d3368fb2.jpg` | `depositphotos_6657863-stock-photo-single-red-apple-with-leaf.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x424, bright=216.08) |
| `Apple leaf` | `flat,1000x1000,075,f.u2_71a02f6e0585.jpg` | `flat,1000x1000,075,f.u2.jpg` | `excluded_quality` | quality_gate=overexposed (size=1000x878, bright=209.21) |
| `Apple leaf` | `fresh-wet-green-apple-leaf-water-drops-isolated-white-background-31353097_22eb81eb54de.jpg` | `fresh-wet-green-apple-leaf-water-drops-isolated-white-background-31353097.jpg` | `excluded_quality` | quality_gate=overexposed (size=1225x1300, bright=211.24) |
| `Apple leaf` | `fruit_apple_apple-tree_wallpaper_EA60026_45cec1db0967.jpg` | `fruit_apple_apple-tree_wallpaper_EA60026.jpg` | `excluded_contradiction` | Filename contains contradicting token 'wallpaper' |
| `Apple leaf` | `green-apple-fruits-leaf-16266077_6be3009bfb28.jpg` | `green-apple-fruits-leaf-16266077.jpg` | `excluded_quality` | quality_gate=overexposed (size=1275x1300, bright=219.37) |
| `Apple leaf` | `green-apple-fruits-leaf-25050127_a4b33b8f7352.jpg` | `green-apple-fruits-leaf-25050127.jpg` | `excluded_quality` | quality_gate=overexposed (size=1300x1380, bright=223.65) |
| `Apple leaf` | `green-apple-leaf-26110796_66fe0646784b.jpg` | `green-apple-leaf-26110796.jpg` | `excluded_quality` | quality_gate=overexposed (size=1056x1300, bright=225.45) |
| `Apple leaf` | `green-apple-leaf-slice-isolated-white-ripe-background-clipping-path-42352971_678c1cdca80e.jpg` | `green-apple-leaf-slice-isolated-white-ripe-background-clipping-path-42352971.jpg` | `excluded_quality` | quality_gate=overexposed (size=1300x1083, bright=221.9) |
| `Apple leaf` | `green-apple-leaf-slice-isolated-white-ripe-background-clipping-path-44598638_e41962bab640.jpg` | `green-apple-leaf-slice-isolated-white-ripe-background-clipping-path-44598638.jpg` | `excluded_quality` | quality_gate=overexposed (size=1300x1135, bright=222.76) |
| `Apple leaf` | `green-apple-leaf-slice-isolated-white-ripe-background-clipping-path-45471482_befe1c96bfa4.jpg` | `green-apple-leaf-slice-isolated-white-ripe-background-clipping-path-45471482.jpg` | `excluded_intra_train_dup` | Intra-train near-duplicate of 'train/Apple leaf/depositphotos_55202179-stock-photo-green-apple-with-leaf-and_092faa128466.jpg' (dHash Hamming=5) |
| `Apple leaf` | `green-apple-leaf-white-background-33503979_79cd40ad50af.jpg` | `green-apple-leaf-white-background-33503979.jpg` | `excluded_quality` | quality_gate=overexposed (size=1300x1137, bright=224.1) |
| `Apple leaf` | `green-leaf-apple-tree-14300049_0f766adf33fa.jpg` | `green-leaf-apple-tree-14300049.jpg` | `excluded_quality` | quality_gate=overexposed (size=955x1300, bright=222.07) |
| `Apple leaf` | `green-leaf-apple-tree-isolated-white-background-33032695_4a42b6603c7a.jpg` | `green-leaf-apple-tree-isolated-white-background-33032695.jpg` | `excluded_quality` | quality_gate=overexposed (size=1300x967, bright=201.49) |
| `Apple leaf` | `green-leaf-picture-id177130309_b=1&k=6&m=177130309&s=612x612&w=0&h=VP3U0AM5j0fvQ_b904ed7f2c19.jpg` | `green-leaf-picture-id177130309?b=1&k=6&m=177130309&s=612x612&w=0&h=VP3U0AM5j0fvQqOwuI5f7cmb2Ji88mVep0eoXQaJRfs=.jpg` | `excluded_quality` | quality_gate=overexposed (size=612x408, bright=191.26) |
| `Apple leaf` | `leaf-apple-tree-one-green-isolated-41556482_f2fed74f156d.jpg` | `leaf-apple-tree-one-green-isolated-41556482.jpg` | `excluded_quality` | quality_gate=overexposed (size=1371x1300, bright=233.34) |
| `Apple leaf` | `leaves-isolated-on-white-background-picture-id537925565_k=6&m=537925565&s=612x61_5f8adc8eb87b.jpg` | `leaves-isolated-on-white-background-picture-id537925565?k=6&m=537925565&s=612x612&w=0&h=Ogzc4YHTI4i4q9aiTIG6Zq2sAMv6xTKiDlCmYANlzK8=.jpg` | `excluded_quality` | quality_gate=overexposed (size=612x612, bright=199.61) |
| `Apple leaf` | `red-apple-green-leaf-isolated-white-background-57496220_f795b3448b4f.jpg` | `red-apple-green-leaf-isolated-white-background-57496220.jpg` | `excluded_quality` | quality_gate=overexposed (size=1249x1300, bright=194.57) |
| `Apple leaf` | `red-apple-leaves-309078_1ae9acbe22be.jpg` | `red-apple-leaves-309078.jpg` | `excluded_quality` | quality_gate=overexposed (size=957x1300, bright=214.94) |
| `Apple leaf` | `ripe-red-apple-with-green-leaf-isolated-on-white-picture-id184640296_s=612x612_5675f22a45f4.jpg` | `ripe-red-apple-with-green-leaf-isolated-on-white-picture-id184640296?s=612x612.jpg` | `excluded_quality` | quality_gate=overexposed (size=612x603, bright=186.88) |
| `Apple leaf` | `ripe-red-apple-with-leaf-picture-id117485645_b=1&k=6&m=117485645&s=612x612&w=0&h_1c769f9b421f.jpg` | `ripe-red-apple-with-leaf-picture-id117485645?b=1&k=6&m=117485645&s=612x612&w=0&h=Ii96HYzF-2E5ky-IcXbVhvEFvU28o0rlkwagb7T6LhY=.jpg` | `excluded_quality` | quality_gate=overexposed (size=612x428, bright=204.79) |
| `Apple leaf` | `shiny-red-apple-green-leaf-isolated-white-background-56202743_7104c0332208.jpg` | `shiny-red-apple-green-leaf-isolated-white-background-56202743.jpg` | `excluded_quality` | quality_gate=overexposed (size=1383x1300, bright=201.19) |
| `Apple leaf` | `stock-photo-apple-leaf-isolated-on-white-background-287560226_c9c9076196fd.jpg` | `stock-photo-apple-leaf-isolated-on-white-background-287560226.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x360, bright=202.78) |
| `Apple leaf` | `stock-photo-apple-leaf-set-isolated-on-white-background-300957002_e201f6fc604e.jpg` | `stock-photo-apple-leaf-set-isolated-on-white-background-300957002.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x331, bright=204.98) |
| `Apple leaf` | `stock-photo-apple-leaves-collection-isolated-on-white-background-373945045_5161836ee8cd.jpg` | `stock-photo-apple-leaves-collection-isolated-on-white-background-373945045.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x435, bright=213.63) |
| `Apple leaf` | `stock-photo-apple-leaves-isolated-on-a-white-background-leaf-from-an-apple-tree-_0e4928209a63.jpg` | `stock-photo-apple-leaves-isolated-on-a-white-background-leaf-from-an-apple-tree-cut-from-background-520909219.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x358, bright=214.89) |
| `Apple leaf` | `stock-photo-apple-leaves-isolated-on-the-white-background-729570907_635ca6d5bcce.jpg` | `stock-photo-apple-leaves-isolated-on-the-white-background-729570907.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x378, bright=219.0) |
| `Apple leaf` | `stock-photo-apple-leaves-isolated-on-white-background-232913425_e05239a9d029.jpg` | `stock-photo-apple-leaves-isolated-on-white-background-232913425.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x392, bright=197.07) |
| `Apple leaf` | `stock-photo-apple-leaves-isolated-on-white-background-295979933_d14ffd645d33.jpg` | `stock-photo-apple-leaves-isolated-on-white-background-295979933.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x470, bright=202.72) |
| `Apple leaf` | `stock-photo-apple-leaves-isolated-on-white-background-326520134_4252c6896995.jpg` | `stock-photo-apple-leaves-isolated-on-white-background-326520134.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x430, bright=211.67) |
| `Apple leaf` | `stock-photo-apple-leaves-isolated-on-white-collection-197880929_e5589153de06.jpg` | `stock-photo-apple-leaves-isolated-on-white-collection-197880929.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x470, bright=193.74) |
| `Apple leaf` | `stock-photo-apple-leaves-set-isolated-on-white-271652246_a2221cf842bc.jpg` | `stock-photo-apple-leaves-set-isolated-on-white-271652246.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x380, bright=215.8) |
| `Apple leaf` | `stock-photo-apple-tree-leaf-isolated-on-a-white-622503302_90d50cf0eb4c.jpg` | `stock-photo-apple-tree-leaf-isolated-on-a-white-622503302.jpg` | `excluded_quality` | quality_gate=overexposed (size=440x470, bright=216.95) |
| `Apple leaf` | `stock-photo-fresh-apple-leaf-isolated-on-white-collection-407823346_d84d0e1670f6.jpg` | `stock-photo-fresh-apple-leaf-isolated-on-white-collection-407823346.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x470, bright=202.86) |
| `Apple leaf` | `stock-photo-green-apple-leaf-clipping-path-258728936_0b3f594a1223.jpg` | `stock-photo-green-apple-leaf-clipping-path-258728936.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x365, bright=211.62) |
| `Apple leaf` | `stock-photo-green-apple-leaf-isolated-on-white-with-clipping-path-195130079_80fe65780f54.jpg` | `stock-photo-green-apple-leaf-isolated-on-white-with-clipping-path-195130079.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x361, bright=210.51) |
| `Apple leaf` | `stock-photo-green-apple-leaves-on-the-white-background-796491496_1ded5eca5c71.jpg` | `stock-photo-green-apple-leaves-on-the-white-background-796491496.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x367, bright=210.78) |
| `Apple leaf` | `stock-photo-isolated-apple-green-granny-smith-apple-with-leaf-isolated-on-white-_1511cb834156.jpg` | `stock-photo-isolated-apple-green-granny-smith-apple-with-leaf-isolated-on-white-background-60343762.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x396, bright=214.18) |
| `Apple leaf` | `stock-photo-one-green-leaf-of-apple-tree-isolated-on-white-background-close-up-s_f8a61373ae60.jpg` | `stock-photo-one-green-leaf-of-apple-tree-isolated-on-white-background-close-up-studio-photography-102522179.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x387, bright=208.33) |
| `Apple leaf` | `stock-photo-red-apple-with-green-leaf-isolated-on-white-background-with-clipping_c522d8f1db1f.jpg` | `stock-photo-red-apple-with-green-leaf-isolated-on-white-background-with-clipping-path-327512429.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x400, bright=217.07) |
| `Apple leaf` | `stock-photo-red-apple-with-leaf-124592107_9f3085268a1f.jpg` | `stock-photo-red-apple-with-leaf-124592107.jpg` | `excluded_quality` | quality_gate=overexposed (size=1500x1600, bright=189.9) |
| `Apple leaf` | `stock-photo-red-apple-with-leaf-138430751_06fc762538ba.jpg` | `stock-photo-red-apple-with-leaf-138430751.jpg` | `excluded_quality` | quality_gate=overexposed (size=441x470, bright=205.7) |
| `Apple leaf` | `stock-photo-sweet-apple-with-leaf-111143150_e3de1631fea0.jpg` | `stock-photo-sweet-apple-with-leaf-111143150.jpg` | `excluded_quality` | quality_gate=overexposed (size=450x380, bright=199.33) |
| `Apple leaf` | `yellow-apple-leaves-isolated-10868989_e9461348cb55.jpg` | `yellow-apple-leaves-isolated-10868989.jpg` | `excluded_quality` | quality_gate=overexposed (size=1385x1300, bright=229.07) |
| `Apple leaf` | `yellow-ripe-apple-leaf-27092797_89f048185b76.jpg` | `yellow-ripe-apple-leaf-27092797.jpg` | `excluded_quality` | quality_gate=overexposed (size=1180x1300, bright=225.44) |
| `Apple rust leaf` | `apple-leaf-rust-and-cedar-apple-roestella-pirata-report-of-the-of-picture-id6294_b54a1bc46008.jpg` | `apple-leaf-rust-and-cedar-apple-roestella-pirata-report-of-the-of-picture-id629456105?s=612x612.jpg` | `excluded_quality` | quality_gate=overexposed (size=382x612, bright=202.8) |
| `Apple rust leaf` | `apple_leaf.JPG_a15d1229651a.jpg` | `apple_leaf.JPG.jpg` | `excluded_quality` | quality_gate=overexposed (size=640x480, bright=228.36) |
| `Apple rust leaf` | `Apple_Scab164_d0ed983d59ce.jpg` | `Apple_Scab164.jpg` | `excluded_contradiction` | Filename contains contradicting token 'scab' |
| `Apple rust leaf` | `apples_black-rot_01_zoom_51a8dd5180ce.jpg` | `apples_black-rot_01_zoom.jpg` | `excluded_contradiction` | Filename contains contradicting token 'black-rot' |
| `Apple rust leaf` | `apples_rusts+apple-scab_df5b31c1597c.jpg` | `apples_rusts+apple-scab.jpg` | `excluded_contradiction` | Filename contains contradicting token 'scab' |
| `Apple rust leaf` | `thumb-20130802_111648_d14264c6bc2c.jpg` | `thumb-20130802_111648.jpg` | `excluded_intra_train_dup` | Intra-train near-duplicate of 'train/Apple rust leaf/20130802_111648_c7fee1f663ba.jpg' (dHash Hamming=0) |
| `Corn Gray leaf spot` | `2015070295153021_7a9496830247.jpg` | `2015070295153021.jpg` | `excluded_test_dhash_leak` | Near-duplicate of test image 'Corn leaf blight/2015070295153021.jpg' (dHash Hamming=0) |
| `Corn Gray leaf spot` | `corn-gray-leaf-spot-f4_84058aeb3dd9.jpg` | `corn-gray-leaf-spot-f4.jpg` | `excluded_test_dhash_leak` | Near-duplicate of test image 'Corn leaf blight/corn-gray-leaf-spot-f4.jpg' (dHash Hamming=0) |
| `Corn Gray leaf spot` | `Figure%201%20Gray%20leaf%20spot%20and%20Northern%20corn%20leaf%20blight_cead75e33ef8.jpg` | `Figure%201%20Gray%20leaf%20spot%20and%20Northern%20corn%20leaf%20blight.jpg` | `excluded_contradiction` | Filename contains contradicting token 'northern' |
| `Corn leaf blight` | `2-3%20Gray%20leaf%20spot%20BRUCE_5d82c42a043f.jpg` | `2-3%20Gray%20leaf%20spot%20BRUCE.jpg` | `excluded_contradiction` | Filename contains contradicting token 'gray' |
| `Corn leaf blight` | `28430_web_3bf86fd9e4e4.jpg` | `28430_web.jpg` | `excluded_intra_train_dup` | Intra-train near-duplicate of 'train/Corn leaf blight/28430_rel_43e415e111c6.jpg' (dHash Hamming=0) |
| `Corn leaf blight` | `bacterial-corn-300x300_ccaa8ff0e0fb.jpg` | `bacterial-corn-300x300.jpg` | `excluded_intra_train_dup` | Intra-train near-duplicate of 'train/Corn leaf blight/bacterial-corn-1_fa74103a259a.jpg' (dHash Hamming=0) |
| `Corn leaf blight` | `bacterial-leaf-streak-corn_8a0cebe59c63.jpg` | `bacterial-leaf-streak-corn.jpg` | `excluded_contradiction` | Filename contains contradicting token 'streak' |
| `Corn leaf blight` | `bacterial-leaf-streak-of-corn-450-F1_222d3dffe2d5.jpg` | `bacterial-leaf-streak-of-corn-450-F1.jpg` | `excluded_contradiction` | Filename contains contradicting token 'streak' |
| `Corn leaf blight` | `bacterial-leaf-streak-of-corn_fec7ea8aa43c.jpg` | `bacterial-leaf-streak-of-corn.jpg` | `excluded_contradiction` | Filename contains contradicting token 'streak' |
| `Corn leaf blight` | `BacterialLeafStreakinCornImage1.png_e239d744f52a.jpg` | `BacterialLeafStreakinCornImage1.png.jpg` | `excluded_contradiction` | Filename contains contradicting token 'streak' |
| `Corn leaf blight` | `Corn+Blight+1970+Fungus%3A+Southern+Corn+Leaf+Blight_325d76cfcbf1.jpg` | `Corn+Blight+1970+Fungus%3A+Southern+Corn+Leaf+Blight.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn leaf blight` | `corn-bacterial-leaf-streak-backlit-severe-lesions_2cdd1b4e0805.jpg` | `corn-bacterial-leaf-streak-backlit-severe-lesions.jpg` | `excluded_contradiction` | Filename contains contradicting token 'streak' |
| `Corn leaf blight` | `corn-bacterial-leaf-streak-f1.JPG_de954868c89f.jpg` | `corn-bacterial-leaf-streak-f1.JPG.jpg` | `excluded_contradiction` | Filename contains contradicting token 'streak' |
| `Corn leaf blight` | `corn-bacterial-leaf-streak-f4_5879ce3b15d3.jpg` | `corn-bacterial-leaf-streak-f4.jpg` | `excluded_contradiction` | Filename contains contradicting token 'streak' |
| `Corn leaf blight` | `corn-bacterial-leaf-streak-f7a-b_27815e5e7506.jpg` | `corn-bacterial-leaf-streak-f7a-b.jpg` | `excluded_contradiction` | Filename contains contradicting token 'streak' |
| `Corn leaf blight` | `corn-bacterial-leaf-streak-narrow-stripes_c8aa8f8c65cf.jpg` | `corn-bacterial-leaf-streak-narrow-stripes.jpg` | `excluded_contradiction` | Filename contains contradicting token 'stripe' |
| `Corn leaf blight` | `corn-bacterial-leaf-streak-V4-AdamsCnty-THartman-F1a_f19ccd80b14e.jpg` | `corn-bacterial-leaf-streak-V4-AdamsCnty-THartman-F1a.jpg` | `excluded_contradiction` | Filename contains contradicting token 'streak' |
| `Corn leaf blight` | `corn-bacterial-leaf-streak-zoomed_1ad460abb82d.jpg` | `corn-bacterial-leaf-streak-zoomed.jpg` | `excluded_contradiction` | Filename contains contradicting token 'streak' |
| `Corn leaf blight` | `corn-baterial-leaf-stripe-f1b.JPG_6debbe30c28e.jpg` | `corn-baterial-leaf-stripe-f1b.JPG.jpg` | `excluded_contradiction` | Filename contains contradicting token 'stripe' |
| `Corn leaf blight` | `corn-disease-update-fig-2-diplodia-leaf-streak1_61739310294f.jpg` | `corn-disease-update-fig-2-diplodia-leaf-streak1.jpg` | `excluded_contradiction` | Filename contains contradicting token 'streak' |
| `Corn leaf blight` | `Corn-GLS-Picture2-e1403817927977-1024x416_1ed789c4489f.jpg` | `Corn-GLS-Picture2-e1403817927977-1024x416.jpg` | `excluded_contradiction` | Filename contains contradicting token 'gls' |
| `Corn leaf blight` | `Corn-Gray-Leaf-Spot-7-31-F2_5235f185db2c.jpg` | `Corn-Gray-Leaf-Spot-7-31-F2.jpg` | `excluded_contradiction` | Filename contains contradicting token 'gray' |
| `Corn leaf blight` | `Corn-gray-leaf-spot-8-14-15-F1_0364aedc9ba9.jpg` | `Corn-gray-leaf-spot-8-14-15-F1.jpg` | `excluded_contradiction` | Filename contains contradicting token 'gray' |
| `Corn leaf blight` | `Corn-gray-leaf-spot-8-21_7b04fa75a20f.jpg` | `Corn-gray-leaf-spot-8-21.jpg` | `excluded_contradiction` | Filename contains contradicting token 'gray' |
| `Corn leaf blight` | `Corn-gray-leaf-spot-F2-8-7-15_6eb410dfc170.jpg` | `Corn-gray-leaf-spot-F2-8-7-15.jpg` | `excluded_contradiction` | Filename contains contradicting token 'gray' |
| `Corn leaf blight` | `corn-gray-leaf-spot-f5_5a63f3061d07.jpg` | `corn-gray-leaf-spot-f5.jpg` | `excluded_contradiction` | Filename contains contradicting token 'gray' |
| `Corn leaf blight` | `corn-mature-bacterial-leaf-streak_c33c7d1c1425.jpg` | `corn-mature-bacterial-leaf-streak.jpg` | `excluded_contradiction` | Filename contains contradicting token 'streak' |
| `Corn leaf blight` | `corn-short-backlit-Xanth-lesions-halos-f2_00ef06f7ee3a.jpg` | `corn-short-backlit-Xanth-lesions-halos-f2.jpg` | `excluded_intra_train_dup` | Intra-train near-duplicate of 'train/Corn leaf blight/corn-short-backlit-Xanth-lesions-halos-f2-_92d9e1182cf5.jpg' (dHash Hamming=3) |
| `Corn leaf blight` | `corn_gray_leaf_spot_44a32d8a89f4.jpg` | `corn_gray_leaf_spot.jpg` | `excluded_contradiction` | Filename contains contradicting token 'gray' |
| `Corn leaf blight` | `gls99-anamosa-400x334_82c09ed23f0e.jpg` | `gls99-anamosa-400x334.jpg` | `excluded_contradiction` | Filename contains contradicting token 'gls' |
| `Corn leaf blight` | `GLSvsNCLB_d5629c43a91f.jpg` | `GLSvsNCLB.jpg` | `excluded_contradiction` | Filename contains contradicting token 'gls' |
| `Corn leaf blight` | `gray-leaf-spot-lesions-F4_a2333983275f.jpg` | `gray-leaf-spot-lesions-F4.jpg` | `excluded_contradiction` | Filename contains contradicting token 'gray' |
| `Corn leaf blight` | `gray-leaf-spot-severe--_35cc9d6f18e2.jpg` | `gray-leaf-spot-severe--.jpg` | `excluded_contradiction` | Filename contains contradicting token 'gray' |
| `Corn leaf blight` | `IMG_42231_6467d42b7ea1.jpg` | `IMG_42231.jpg` | `excluded_test_dhash_leak` | Near-duplicate of test image 'Corn Gray leaf spot/IMG_42231.jpg' (dHash Hamming=0) |
| `Corn leaf blight` | `Northern-corn-leaf-blight-NM-F2_78bba756d1c7.jpg` | `Northern-corn-leaf-blight-NM-F2.jpg` | `excluded_intra_train_dup` | Intra-train near-duplicate of 'train/Corn leaf blight/Figure-2-_0729f98c871b.jpg' (dHash Hamming=0) |
| `Corn leaf blight` | `Northern-Corn-Leaf-Blight.ashx_0435af2900a2.jpg` | `Northern-Corn-Leaf-Blight.ashx.jpg` | `excluded_intra_train_dup` | Intra-train near-duplicate of 'train/Corn leaf blight/agriculture-crop-disease-northern-corn-leaf-blight-fungus-exserohilum-FRA00E_db85ce20765a.jpg' (dHash Hamming=1) |
| `Corn leaf blight` | `Risk+factors+for+Goss%E2%80%99s+wilt+and+leaf+blight+Percent+surface+residue_e580f9e3faa6.jpg` | `Risk+factors+for+Goss%E2%80%99s+wilt+and+leaf+blight+Percent+surface+residue.jpg` | `excluded_quality` | quality_gate=overexposed (size=960x720, bright=186.59) |
| `Corn leaf blight` | `Southern-Corn-Leaf-Blight-USDA.ashx_w=770_02c3b2a1d79e.jpg` | `Southern-Corn-Leaf-Blight-USDA.ashx?w=770.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `Corn-Common-Rust_0375b0e36ec3.jpg` | `Corn-Common-Rust.jpg` | `excluded_intra_train_dup` | Intra-train near-duplicate of 'train/Corn rust leaf/Corn-Common-Rust-300x225_0a3ce78684fb.jpg' (dHash Hamming=0) |
| `Corn rust leaf` | `corn-southern-rust-2_b53ba9cb90dc.jpg` | `corn-southern-rust-2.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `Corn-Southern-Rust-7-17-F1_8771b5ceb67d.jpg` | `Corn-Southern-Rust-7-17-F1.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `Corn-southern-rust-advanced-F1b-8-7-15_b772492497f7.jpg` | `Corn-southern-rust-advanced-F1b-8-7-15.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `Corn-southern-rust-C-Schleicher-7-31-F1_6697f72e5782.jpg` | `Corn-southern-rust-C-Schleicher-7-31-F1.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `Corn-southern-rust-early-F1a-8-7-15_469d597ccf89.jpg` | `Corn-southern-rust-early-F1a-8-7-15.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `Corn-southern-rust-F1%20%281%29_3418d605420f.jpg` | `Corn-southern-rust-F1%20%281%29.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `corn-southern-rust-pustules.JPG_itok=VXIzyv8m_6b3eff867420.jpg` | `corn-southern-rust-pustules.JPG?itok=VXIzyv8m.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `corn-southern-rust-spores_6b01d20cdde2.jpg` | `corn-southern-rust-spores.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `COURTESY_southernrust-greyleaf_62332b712744.jpg` | `COURTESY_southernrust-greyleaf.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `Faske%20Southern%20rust%20of%20corn_4ccb6012afc1.jpg` | `Faske%20Southern%20rust%20of%20corn.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `Figure%201%20early%20southern%20rust.JPG_436c816f0a97.jpg` | `Figure%201%20early%20southern%20rust.JPG.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `Figure-4-stripe-rust_69a64a97cd46.jpg` | `Figure-4-stripe-rust.jpg` | `excluded_contradiction` | Filename contains contradicting token 'stripe' |
| `Corn rust leaf` | `plant-rust-southern-rust-on-corn-leaf-plant-diseases-rust-of-wheat_4aee25ef2710.jpg` | `plant-rust-southern-rust-on-corn-leaf-plant-diseases-rust-of-wheat.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `pu_polysora_ec93e05a5573.jpg` | `pu_polysora.jpg` | `excluded_contradiction` | Filename contains contradicting token 'polysora' |
| `Corn rust leaf` | `Southern%20corn%20rust.ashx_w=600_7c265f59856a.jpg` | `Southern%20corn%20rust.ashx?w=600.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `Southern%20rust_afb626cff45b.jpg` | `Southern%20rust.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `Southern-Corn-Rust.ashx_w=770_d0441d6c0132.jpg` | `Southern-Corn-Rust.ashx?w=770.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `Southern-Corn-Rust1_6eaddd66b258.jpg` | `Southern-Corn-Rust1.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `southern-rust-2_11f2ac3ef09a.jpg` | `southern-rust-2.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `Southern-rust-2_Wise_26288c6ca476.jpg` | `Southern-rust-2_Wise.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `southern-rust-als_0ced692487cf.jpg` | `southern-rust-als.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `southern-rust-close_dc76ab40ba40.jpg` | `southern-rust-close.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `southern-rust-lower-side_8944b063b9a5.jpg` | `southern-rust-lower-side.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `Southern-rust-underside-of-leaf-1_ee7db7d58bc7.jpg` | `Southern-rust-underside-of-leaf-1.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `southern-rust-upper-side-576x1024_85fa5e79fe21.jpg` | `southern-rust-upper-side-576x1024.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `Southern-rust-upper-side-of-leaf-with-pustules-1_be98159db517.jpg` | `Southern-rust-upper-side-of-leaf-with-pustules-1.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `Southern-Rust4-300x200_826f80efb51a.jpg` | `Southern-Rust4-300x200.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `southernrust-seminole-june1_a9ec8f6dd257.jpg` | `southernrust-seminole-june1.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `southernrust1.png_0e19784689c0.jpg` | `southernrust1.png.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `southernrust_d67c3e289e10.jpg` | `southernrust.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `SouthernRustLeaf.png_e11082771fd0.jpg` | `SouthernRustLeaf.png.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `STANDALONE_Southern-corn-rust_01-WEB_304a63192182.jpg` | `STANDALONE_Southern-corn-rust_01-WEB.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Corn rust leaf` | `web1_cusoutherncornrust_57b2a7b3d1c7.jpg` | `web1_cusoutherncornrust.jpg` | `excluded_contradiction` | Filename contains contradicting token 'southern' |
| `Potato leaf early blight` | `1024px-Phytophthora_infestans_potato_%27Dor%C3%A9%27%2C_aardappelziekte_Dor%C3%A_4f33766148e8.jpg` | `1024px-Phytophthora_infestans_potato_%27Dor%C3%A9%27%2C_aardappelziekte_Dor%C3%A9.jpg` | `excluded_contradiction` | Filename contains contradicting token 'phytophthora' |
| `Potato leaf early blight` | `1200px-Late_blight_on_potato_leaf_2_08d2ca346c7d.jpg` | `1200px-Late_blight_on_potato_leaf_2.jpg` | `excluded_contradiction` | Filename contains contradicting token 'late' |
| `Potato leaf early blight` | `1421_0.jpeg_itok=FMtmgePj_b4b700e15327.jpg` | `1421_0.jpeg?itok=FMtmgePj.jpg` | `excluded_test_dhash_leak` | Near-duplicate of test image 'Potato leaf late blight/1421_0.jpeg_itok=FMtmgePj.jpg' (dHash Hamming=0) |
| `Potato leaf early blight` | `21-late%20blight-early%20symptoms%20potato_8330337d9638.jpg` | `21-late%20blight-early%20symptoms%20potato.jpg` | `excluded_contradiction` | Filename contains contradicting token 'late' |
| `Potato leaf early blight` | `500px-Tomato_Early_Blight_Leaf_323f91e61736.jpg` | `500px-Tomato_Early_Blight_Leaf.jpg` | `excluded_contradiction` | Filename contains contradicting token 'tomato' |
| `Potato leaf early blight` | `5688742112_147f33b89d_Phytophthora-Infestans_3d80eb04b6ff.jpg` | `5688742112_147f33b89d_Phytophthora-Infestans.jpg` | `excluded_contradiction` | Filename contains contradicting token 'phytophthora' |
| `Potato leaf early blight` | `5816740026_d42ef24413_Phytophthora-Infestans_b8bac1fffec4.jpg` | `5816740026_d42ef24413_Phytophthora-Infestans.jpg` | `excluded_contradiction` | Filename contains contradicting token 'phytophthora' |
| `Potato leaf early blight` | `early-blight-or-target-spot-alternaria-solani-lesions-on-a-tomato-by9j8r_c462b62daa7d.jpg` | `early-blight-or-target-spot-alternaria-solani-lesions-on-a-tomato-by9j8r.jpg` | `excluded_contradiction` | Filename contains contradicting token 'tomato' |
| `Potato leaf early blight` | `early-blight-or-targfet-spot-alternaria-solani-lesions-on-a-tomato-ACG8W6_4d9058327d09.jpg` | `early-blight-or-targfet-spot-alternaria-solani-lesions-on-a-tomato-ACG8W6.jpg` | `excluded_contradiction` | Filename contains contradicting token 'tomato' |
| `Potato leaf early blight` | `early-blight-septoria-ls-fig-1_a81d02e538c7.jpg` | `early-blight-septoria-ls-fig-1.jpg` | `excluded_contradiction` | Filename contains contradicting token 'septoria' |
| `Potato leaf early blight` | `Early_Blight_of_Tomato177_d573ba980c31.jpg` | `Early_Blight_of_Tomato177.jpg` | `excluded_contradiction` | Filename contains contradicting token 'tomato' |
| `Potato leaf early blight` | `Early_blight_on_tomato_leaves_7871930010-Fairfax_b0756d2912c2.jpg` | `Early_blight_on_tomato_leaves_7871930010-Fairfax.jpg` | `excluded_contradiction` | Filename contains contradicting token 'tomato' |
| `Potato leaf early blight` | `irish-blight-symptoms-on-potato-leaves-atmf8b_4a784daa4431.jpg` | `irish-blight-symptoms-on-potato-leaves-atmf8b.jpg` | `excluded_test_dhash_leak` | Near-duplicate of test image 'Potato leaf late blight/irish-blight-symptoms-on-potato-leaves-atmf8b.jpg' (dHash Hamming=0) |
| `Potato leaf early blight` | `pe-mi-lateblightleaf_0e2397cfd366.jpg` | `pe-mi-lateblightleaf.jpg` | `excluded_contradiction` | Filename contains contradicting token 'late' |
| `Potato leaf early blight` | `potato-blight-damage-on-leaves-caused-by-fungus-phytophthora-picture-id505322893_9eac7d1b1eaa.jpg` | `potato-blight-damage-on-leaves-caused-by-fungus-phytophthora-picture-id505322893.jpg` | `excluded_contradiction` | Filename contains contradicting token 'phytophthora' |
| `Potato leaf early blight` | `potato-blight-phytophthora-infestans-close-up-of-upper-surface-of-bmmrxd_f59a07c53d41.jpg` | `potato-blight-phytophthora-infestans-close-up-of-upper-surface-of-bmmrxd.jpg` | `excluded_contradiction` | Filename contains contradicting token 'phytophthora' |
| `Potato leaf early blight` | `potato-blight-phytophthora-infestans-showing-infected-leaf-top-surface-bmmrtd_abb19942172f.jpg` | `potato-blight-phytophthora-infestans-showing-infected-leaf-top-surface-bmmrtd.jpg` | `excluded_contradiction` | Filename contains contradicting token 'phytophthora' |
| `Potato leaf early blight` | `Potato_Early_Blight_%26_Late_Blight_01499053785e.jpg` | `Potato_Early_Blight_%26_Late_Blight.jpg` | `excluded_contradiction` | Filename contains contradicting token 'late' |
| `Potato leaf late blight` | `14321627273_58d893c3e2_b_e9f398db8515.jpg` | `14321627273_58d893c3e2_b.jpg` | `excluded_intra_train_dup` | Intra-train near-duplicate of 'train/Potato leaf early blight/14321627273_58d893c3e2_potato-plant_b7adaf552794.jpg' (dHash Hamming=0) |
| `Potato leaf late blight` | `24064_1_e71577ae4af3.jpg` | `24064_1.jpg` | `excluded_intra_train_dup` | Exact SHA-256 duplicate (e5f14a70fc7a) |
| `Potato leaf late blight` | `backus-056-potato-blight_c2f8226d59d4.jpg` | `backus-056-potato-blight.jpg` | `excluded_test_dhash_leak` | Near-duplicate of test image 'Potato leaf early blight/backus-056-potato-blight.jpg' (dHash Hamming=0) |
| `Potato leaf late blight` | `early_blight_3786fbcdff1d.jpg` | `early_blight.jpg` | `excluded_contradiction` | Filename contains contradicting token 'early' |
| `Potato leaf late blight` | `Late+Blight+of+Potato+and+Tomato_1762c7420296.jpg` | `Late+Blight+of+Potato+and+Tomato.jpg` | `excluded_contradiction` | Filename contains contradicting token 'tomato' |
| `Potato leaf late blight` | `Late+blight+on+potato_e852580ca8e0.jpg` | `Late+blight+on+potato.jpg` | `excluded_intra_train_dup` | Intra-train near-duplicate of 'train/Potato leaf early blight/45035_1_01afb65e2070.jpg' (dHash Hamming=2) |
| `Potato leaf late blight` | `late-blight-leaf-figure1_dfa963d91edb.jpg` | `late-blight-leaf-figure1.jpg` | `excluded_quality` | quality_gate=too_dark (size=400x195, bright=34.91) |
| `Potato leaf late blight` | `potato_ocw_lateblight-earlyblight_3363160d57c3.jpg` | `potato_ocw_lateblight-earlyblight.jpg` | `excluded_contradiction` | Filename contains contradicting token 'early' |
