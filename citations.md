### R1. Bilateral shank placement, sampling, ranges, and symmetry

Maqbool, H. F., Mahmood, I., Ali, A., Iqbal, N., Seong, J.-T., Dehghani-Sanij, A. A., Alaziz, S. N., and Awad, M. I. (2024). "Gait asymmetrical evaluation of lower limb amputees using wearable inertial sensors." *Heliyon*.

- DOI: https://doi.org/10.1016/j.heliyon.2024.e32207
- Full text: https://pmc.ncbi.nlm.nih.gov/articles/PMC11225666/

Directly supports:

- One six-axis IMU on the lateral shank of each limb
- Bilateral acquisition at 100 Hz
- +/-4 g accelerometer and +/-500 degrees/s gyroscope ranges as an initial configuration
- Sagittal-plane shank angular velocity and longitudinal acceleration
- Temporal gait parameters, coefficient of variation, and signed symmetry index
- Repeated slow, normal, and fast walking trials

### R2. Simulated gait abnormality, 8 Hz filtering, and shank peak detection

Gill, S., Seth, N., and Scheme, E. (2020). "A Multi-Sensor Cane Can Detect Changes in Gait Caused by Simulated Gait Abnormalities and Walking Terrains." *Sensors*, 20(3), 631.

- DOI: https://doi.org/10.3390/s20030631
- Article: https://www.mdpi.com/1424-8220/20/3/631

Directly supports:

- Testing deliberately simulated gait abnormalities
- Shank medial-lateral gyroscope angular velocity as a gait-event signal
- Sixth-order Butterworth low-pass filtering with an 8 Hz cutoff for IMU data
- Thresholded gyroscope peak detection for peak-swing events and stride segmentation

Important limitation:

- The study manually selected an optimal threshold for each participant and condition. Our mean/SD, median/MAD, percentile, and hysteresis thresholds are reproducible alternatives to test; they are not claimed to reproduce the paper's threshold exactly.

### R3. Sensor placement and walking-task sensitivity

Niswander, W., and Kontson, K. (2021). "Evaluating the Impact of IMU Sensor Location and Walking Task on Accuracy of Gait Event Detection Algorithms." *Sensors*, 21(12), 3989.

- DOI: https://doi.org/10.3390/s21123989
- Article: https://www.mdpi.com/1424-8220/21/12/3989

Directly supports:

- Shank and foot IMUs as useful distal placements for gait-event detection
- Using three-axis acceleration and rotational velocity
- Treating placement and walking task as controlled experimental factors
- Evaluating straight and curved walking separately rather than assuming identical performance

### R4. Shank gyroscope gait-event detection

Catalfamo, P., Ghoussayni, S., and Ewins, D. (2010). "Gait Event Detection on Level Ground and Incline Walking Using a Rate Gyroscope." *Sensors*, 10(6), 5683-5702.

- DOI: https://doi.org/10.3390/s100605683
- Full text: https://pmc.ncbi.nlm.nih.gov/articles/PMC3247727/

Directly supports:

- Lower-leg rate-gyroscope signals for gait-event detection
- Identifying characteristic swing peaks and adjacent gait events
- Checking an algorithm across more than one walking condition

### R5. Alternative angular-velocity filtering and peak restrictions

Renggli, D., Graf, C., Tachatos, N., Singh, N., Meboldt, M., Taylor, W. R., Stieglitz, L., and Schmid Daners, M. (2020). "Wearable Inertial Measurement Units for Assessing Gait in Real-World Environments." *Frontiers in Physiology*, 11, 90.

- DOI: https://doi.org/10.3389/fphys.2020.00090
- Full text: https://pmc.ncbi.nlm.nih.gov/articles/PMC7044412/

Directly supports:

- First-order Butterworth filtering of angular velocity at 12 Hz as a comparison strategy
- Maxima/minima searches for gait-event detection
- Minimum peak-separation and peak-prominence restrictions
- The importance of synchronization for multiple wearable sensors

### R6. Stride-time variability

Lueken, M., Ten Kate, W. R. T., Valenti, G., Batista, J., Bollheimer, C., Leonhardt, S., and Ngo, C. (2020). "Estimation of Stride Time Variability in Unobtrusive Long-Term Monitoring Using Inertial Measurement Sensors." *IEEE Journal of Biomedical and Health Informatics*, 24(7), 1879-1886.

- DOI: https://doi.org/10.1109/JBHI.2020.2992448
- PubMed: https://pubmed.ncbi.nlm.nih.gov/32386168/

Directly supports:

- Stride-time variability as a gait-monitoring feature
- Evaluating whether variability estimates remain reliable in wearable monitoring

