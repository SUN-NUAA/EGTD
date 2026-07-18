# Multi-Sensor Temperature (MST) Dataset

This repository contains the MST dataset evaluated in our submitted manuscript. 

## Dataset Overview
The dataset (`MST_Dataset.csv`) consists of continuously collected temperature readings over 48 hours in a fully enclosed indoor environment (2,881 timestamps at a 1-minute sampling interval). 

*   **Ground Truth:** Averaged and smoothed readings from a dense array of 49 DS18B20 sensors.
*   **Observations:** 6 time series collected from NTC thermistors with varying nominal resistances, exhibiting heterogeneous noise profiles.

*Note: For detailed information regarding the hardware setup, data acquisition (DAQ) system, and calibration procedures, please refer to the experimental section of our manuscript.*

## Code Availability
The core C++ implementation of the EGTD algorithm will be released in this repository upon the acceptance of the manuscript.