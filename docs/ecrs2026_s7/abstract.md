# Low-Cost RGB-IR Multispectral Imaging for Non-Invasive Archaeological Prospection

**Authors:** Saanvi Nanekar^1,2^; Lakshmi Pamula^1,3^; Ovee Pimpalwadkar^1,4^; Svara Ramakrishnan^1,5^; Shruthi Vijay^1,4^; Vijay Srinivasan^1^

**Affiliations:** ^1^Darth Rappers FIRST LEGO League, North Carolina, USA; ^2^Panther Creek High School, North Carolina, USA; ^3^Durham Academy, North Carolina, USA; ^4^Green Level High School, North Carolina, USA; ^5^Green Hope High School, North Carolina, USA.

*Student authors contributed equally; student-author order is alphabetical by last name.*

**Topic:** S7. Remote Sensing for Cultural Heritage Protection

## Structured Abstract

**Introduction:** Archaeological survey increasingly uses remote sensing to identify buried walls, roads, ditches, and settlement traces before excavation. However, professional multispectral payloads, LiDAR platforms, and ground-imaging systems are often expensive, fragile, and difficult to process in low-resource field settings. We evaluate whether a low-cost RGB-IR camera can provide an accessible first step toward non-invasive cultural-heritage prospection through vegetation-stress mapping.

**Methods:** We built a prototype imaging workflow around an ams OSRAM Mira220 RGB-IR sensor, fixed M12 lens, MidOpt DB850 dual-bandpass filter, and Python processing pipeline. RAW RGB-IR captures were demosaiced, corrected for spectral crosstalk, converted into red and infrared reflectance products, and used to calculate normalized difference vegetation index (NDVI) and false-color maps. To validate measurement behavior, Mira220 outputs were compared with calibrated MAPIR Survey3N RGN imagery from three same-scene vegetation sessions. Paired images were aligned using an ArUco marker and compared using 16 x 16 pixel block averages.

**Results:** Mira220 NDVI maps showed moderate-to-strong agreement with calibrated MAPIR NDVI. Conservative per-session Pearson correlation coefficients were 0.89, 0.78, and 0.69, with corresponding root-mean-square errors of 0.09, 0.17, and 0.13. These results validate the low-cost sensor workflow as a vegetation-index measurement prototype, not yet as an archaeological-feature detector.

**Conclusions:** The Mira220 RGB-IR workflow offers a promising, low-cost path for drone-mountable cultural-heritage remote sensing. Future work should test the system over known archaeological features, add georeferencing, improve field calibration, and tune candidate detection for heritage prospection.

Word count: 233

## Conflict of Interest

The authors declare no conflicts of interest.

## Notes

- This version is intentionally distinct from the SPIE precision-agriculture abstract.
- The cultural-heritage framing comes from the UNEARTHED project notebook and supporting presentation.
- The quantitative results remain the same measured MAPIR comparison data and should not be presented as archaeological detection accuracy.
