import time
import pandas as pd
import mne
import mne_features
import numpy as np
from scipy.fftpack import fft
import antropy as ant

mne.set_log_level('WARNING')



df = pd.read_excel("seizureMetadata.xlsx")
export_df = pd.DataFrame(columns=['id','duration','hjorth_activity_avg','hjorth_activity_max','hjorth_activity_std','hjorth_mobility_freq_avg','hjorth_mobility_freq_max','hjorth_mobility_freq_std','hjorth_complexity_freq_avg','hjorth_complexity_freq_max','hjorth_complexity_freq_std','hjorth_mobility_time_avg','hjorth_mobility_time_max','hjorth_mobility_time_std','hjorth_complexity_time_avg','hjorth_complexity_time_max','hjorth_complexity_time_std','delta_avg','theta_avg','alpha_avg','beta_avg','delta_max','theta_max','alpha_max','beta_max','delta_std','theta_std','alpha_std','beta_std','spectral_entropy_avg','spectral_entropy_min','spectral_entropy_std','lzc_avg','lzc_min','lzc_std','seizure_type','seizure_category','region_count','total_volume','NHS3','seizure_severity','seizure_severity_NMF'])

for index,row in df.iterrows():
    patient = row['Patient']
    seizure = row['Seizure number']
    raw = mne.io.read_raw_edf(f"ifnDataset/{patient}/{seizure}.edf")

    #Change data to microvolts for hjorth params
    mvData = raw.get_data() * 1e6


    #Parameters of interest

    #Duration of seizure
    duration = row['Seizure duration']

    #Hjorth activity
    start_time = time.time()

    hjorth_activity = np.var(mvData,axis=1)

    hjorth_activity_avg = np.mean(hjorth_activity)
    hjorth_activity_max = np.amax(hjorth_activity)
    hjorth_activity_std = np.std(hjorth_activity)

    #Hjorth parameters, frequency domain version
    hjorth_mobility_freq = mne_features.univariate.compute_hjorth_mobility_spect(data=mvData,sfreq=512)

    hjorth_mobility_freq_avg = np.mean(hjorth_mobility_freq)
    hjorth_mobility_freq_max = np.amax(hjorth_mobility_freq)
    hjorth_mobility_freq_std = np.std(hjorth_mobility_freq)

    hjorth_complexity_freq = mne_features.univariate.compute_hjorth_complexity_spect(data=mvData,sfreq=512)

    hjorth_complexity_freq_avg = np.mean(hjorth_complexity_freq)
    hjorth_complexity_freq_max = np.amax(hjorth_complexity_freq)
    hjorth_complexity_freq_std = np.std(hjorth_complexity_freq)

    #Hjorth parameters, time domain version
    hjorth_mobility_time = mne_features.univariate.compute_hjorth_mobility(data=mvData)

    hjorth_mobility_time_avg = np.mean(hjorth_mobility_time)
    hjorth_mobility_time_max = np.amax(hjorth_mobility_time)
    hjorth_mobility_time_std = np.std(hjorth_mobility_time)

    hjorth_complexity_time = mne_features.univariate.compute_hjorth_complexity(data=mvData)

    hjorth_complexity_time_avg = np.mean(hjorth_complexity_time)
    hjorth_complexity_time_max = np.amax(hjorth_complexity_time)
    hjorth_complexity_time_std = np.std(hjorth_complexity_time)

    print(f"Hjorth parameters finished in: {time.time()-start_time:.1f} seconds")

    #Frequency domain conversion
    start_time = time.time()
    bands = {'delta': (0.5, 4), 'theta': (4, 8), 'alpha': (8, 13), 'beta': (13, 30)}
    band_powers = mne_features.univariate.compute_pow_freq_bands(512,raw.get_data(),bands)
    band_powers_2d = band_powers.reshape((-1,4))
    band_power_df = pd.DataFrame(band_powers_2d, index=raw.ch_names, columns=bands.keys())

    #Average band powers
    delta_avg = band_power_df['delta'].mean()
    theta_avg = band_power_df['theta'].mean()
    alpha_avg = band_power_df['alpha'].mean()
    beta_avg = band_power_df['beta'].mean()

    #Max band powers
    delta_max = band_power_df['delta'].max()
    theta_max = band_power_df['theta'].max()
    alpha_max = band_power_df['alpha'].max()
    beta_max = band_power_df['beta'].max()

    #Band standard deviations
    delta_std = band_power_df['delta'].std()
    theta_std = band_power_df['theta'].std()
    alpha_std = band_power_df['alpha'].std()
    beta_std = band_power_df['beta'].std()

    print(f"Band powers finished in: {time.time()-start_time:.1f} seconds")

    #Spectral entropy
    start_time = time.time()

    spectral_entropy_array = ant.spectral_entropy(x=raw.get_data(), sf=512, method='welch', normalize=True)
    spectral_entropy_avg = np.mean(spectral_entropy_array)
    spectral_entropy_min = np.amin(spectral_entropy_array)
    spectral_entropy_std = np.std(spectral_entropy_array)

    print(f"Spectral entropy finished in: {time.time()-start_time:.1f} seconds")

    #Lempel-ziv complexity
    lzc_array = []
    start_time = time.time()

    for single_channel in raw.get_data():
        binary_data = (single_channel > single_channel.mean()).astype(int)
        lzc = ant.lziv_complexity(binary_data, normalize=True)
        lzc_array.append(lzc)

    lzc_avg = np.mean(lzc_array)
    lzc_min = np.amin(lzc_array)
    lzc_std = np.std(lzc_array)
    print(f"LZC finished in: {time.time()-start_time:.1f} seconds")

    #Add everything as a dataframe row
    
    export_df.loc[len(export_df)] = {'id':f"{patient}-{seizure}",'duration':duration,'hjorth_activity_avg':hjorth_activity_avg,'hjorth_activity_max':hjorth_activity_max,'hjorth_activity_std':hjorth_activity_std,'hjorth_mobility_freq_avg':hjorth_mobility_freq_avg,'hjorth_mobility_freq_max':hjorth_mobility_freq_max,'hjorth_mobility_freq_std':hjorth_mobility_freq_std,'hjorth_complexity_freq_avg':hjorth_complexity_freq_avg,'hjorth_complexity_freq_max':hjorth_complexity_freq_max,'hjorth_complexity_freq_std':hjorth_complexity_freq_std,'hjorth_mobility_time_avg':hjorth_mobility_time_avg,'hjorth_mobility_time_max':hjorth_mobility_time_max,'hjorth_mobility_time_std':hjorth_mobility_time_std,'hjorth_complexity_time_avg': hjorth_complexity_time_avg,'hjorth_complexity_time_max': hjorth_complexity_time_max,'hjorth_complexity_time_std': hjorth_complexity_time_std,'delta_avg':delta_avg,'theta_avg':theta_avg,'alpha_avg':alpha_avg,'beta_avg':beta_avg,'delta_max':delta_max,'theta_max':theta_max,'alpha_max':alpha_max,'beta_max':beta_max,'delta_std':delta_std,'theta_std':theta_std,'alpha_std':alpha_std,'beta_std':beta_std,'spectral_entropy_avg':spectral_entropy_avg,'spectral_entropy_min':spectral_entropy_min,'spectral_entropy_std':spectral_entropy_std,'lzc_avg':lzc_avg,'lzc_min':lzc_min,'lzc_std':lzc_std,'seizure_type':row['Seizure type'],'seizure_category':row['Seizure category'],'region_count':row['Number of Regions'],'total_volume':row['Total Volume (cm^3)'],'NHS3':row['NHS3'],'seizure_severity':row['Seizure severity'],'seizure_severity_NMF':row['Seizure severity (NMF)']}
    print(f"{patient}-{seizure} completed!")
    
start_time = time.time()
export_df.to_csv('ifnDataset/seizureFeatures.csv')
print(f"Export completed in {time.time()-start_time} seconds.")
print("File write completed!")


        



    
    


    






    

    