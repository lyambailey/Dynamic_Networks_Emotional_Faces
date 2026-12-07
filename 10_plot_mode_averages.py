#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
The purpose of this script is to plot group-averaged power maps, PSDs, and coherence maps for each mode inferred by DyNeMo, and save figures to disk
"""
#%% Setup

# Import packages
import os
import pandas as pd
import numpy as np
import glob
import datetime
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle 
import yaml
from nilearn import image, datasets
from PIL import Image, ImageDraw, ImageFont 
from plotting_functions import *  # custom functions for plotting modes

# Write out data?
writeOK=False

# Read config file and define paths
with open('0_config.yaml', 'r') as file:
    config = yaml.safe_load(file)
    
subjects_dir = config['dirs']['recon_dir']
proc_dir = config['dirs']['proc_dir']
atlas_dir = config['dirs']['atlas_dir']
model_dir = config['dirs']['model_dir']
results_dir = config['dirs']['results_dir']

orig_mode_order = config['posthoc']['orig_mode_order']
new_mode_order = config['posthoc']['new_mode_order']

# Plotting params
colours = config['misc']['colours']
n_modes = 6

# Other params
run = '3'

# Update model dir according to run #
model_dir = f'{model_dir}_run{run}'

# Make directory for figures
fig_dir = os.path.join(model_dir, "figures")
if writeOK:
    os.makedirs(fig_dir, exist_ok=True)
    
# Define a helper function to pull the most recent version of a file
# Note that this sleects file based on the date & time that they were last
# modified, not the actual datetime printed in the filename 
def recent_fname(path):
    
    # Takes a partial file path
    files = glob.glob(path)
    most_recent_file = max(files, key=os.path.getmtime)
    
    return most_recent_file

# Define helper function to crop whitespace from figures
def crop_to_content(imdata, pad=0):
    nonwhite_pix = (imdata != 255).any(-1)
    rows = np.where(nonwhite_pix.any(1))[0]
    cols = np.where(nonwhite_pix.any(0))[0]
    r0, r1 = rows[0], rows[-1] + 1
    c0, c1 = cols[0], cols[-1] + 1
    r0, c0 = max(r0 - pad, 0), max(c0 - pad, 0)
    r1, c1 = min(r1 + pad, imdata.shape[0]), min(c1 + pad, imdata.shape[1])
    return imdata[r0:r1, c0:c1]

# Files to load
subjects_fname = recent_fname(os.path.join(results_dir, 'subject_order_*.txt')) # contains subjects who went into model training, in the correct order
atlas_fname = os.path.join(atlas_dir, 'MEG_atlas_38_regions_4D.nii.gz')

# Load list of subjects that went into DyNeMo
subjects = np.loadtxt(subjects_fname, dtype=str).tolist()

# Load atlas
atlas = image.load_img(atlas_fname)
coords = np.load(os.path.join(atlas_dir, 'MEG_atlas_38_regions_coords.npy'))
names = np.squeeze(pd.read_csv(os.path.join(atlas_dir, 'MEG_atlas_38_regions_names.csv'), header=None).to_numpy())

# Load DyNeMo outputs
alpha = np.load(os.path.join(model_dir, 'inf_params', 'alp_rw.pkl'),allow_pickle=True)
covs = np.load(os.path.join(model_dir, 'inf_params', 'covs.npy'))
psd = np.load(os.path.join(model_dir, 'spectra', 'psd_rs.npy'))
psd_base = psd[:,1]
psd_coef = psd[:,0]
coh = np.load(os.path.join(model_dir, 'spectra', 'coh.npy'))
freqs = np.load(os.path.join(model_dir, 'spectra', 'f.npy'))

#%% Plot mode PSDs

# Font size for plots
plt.rcParams['font.size'] = 14

# Store PSDs from each mode
mode_psds = []

for mode in range(n_modes):
    mode_power = np.mean(psd_coef[:,mode,:,:], (0,-1))
    
    max_reg = np.argmax(np.mean(psd_coef[:,mode,:,:], (0,-1)))
    base_mean = np.mean(psd_base[:,mode,:,:], 0)
    coef_mean = np.mean(psd_coef[:,mode,:,:], 0)
    mode_psd = (base_mean.T + (coef_mean.T)).T
    
    fig, ax = plt.subplots(figsize=(3.5,2))
    ax.plot(freqs[3:], np.average(mode_psd[:,3:], 0, weights=mode_power), color=colours[mode], linewidth=2, alpha=1, label='Mode PSD')
    ax.plot(freqs[3:], np.mean(base_mean,0)[3:], color='black', linestyle='--', linewidth=2, label='Static PSD')
    
    ax.set_xlabel('Frequency (Hz)')#, fontsize=12)
    ax.set_ylabel('Amplitude')#, fontsize=12)
    ax.set_xlim([4, 40])
    #ax.set_ylim([0,0.15])
    ax.set_yticks([])
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.legend(frameon=False, loc='upper right', bbox_to_anchor=(1, 1.05))#, fontsize=16)
    #ax.set_title(f'Mode {mode+1}')
    plt.tight_layout()
    
    if writeOK:
        fig.savefig(os.path.join(model_dir, 'figures', 'mode_panels', 'mode' + str(mode+1) + '_PSD.png'), dpi=300)
        plt.close()
    
    # Store out. Each element of mode_psds contains both the mode and static PSD
    mode_psds.append([np.average(mode_psd[:,3:], 0, weights=mode_power), 
                      np.mean(base_mean,0)[3:]])
        
#%% Plot mode power maps

mode_maps = []

for mode in range(n_modes):
    coef_mean = np.mean(psd_coef[:,mode,:,:], 0)
    power = np.mean(coef_mean, -1)
    power *= 100
    
    img = make_4d_atlas_nifti(atlas, power)
    fig = surface_brain_plot(img, subjects_dir, 'pial', 'RdBu_r', threshold=0, cbar_label='Coefficient', figsize=(5,5))
    #plt.title(mode_names[mode])
    
    if writeOK:
        fig.savefig(os.path.join(model_dir, 'figures', 'mode_panels', 'mode' + str(mode+1) + '_power.png'), dpi=300)
        plt.close()
        
    # Store out
    mode_maps.append(power)
        
#%% Plot coherence (top 3% of edges)

mode_cohs = []

top_coh = 3 # percent
thresh = 100-top_coh

for mode in range(n_modes):
    mode_coh = np.mean(coh[:,mode,:,:,:], 0)
    freq_range = (freqs>=4) * (freqs<=30)
    conn = np.nanmean(mode_coh[:,:,freq_range], -1)
    triu = np.triu_indices(len(names), k=1)
    np.fill_diagonal(conn, np.nan)
    threshold = np.nanpercentile(np.abs(conn[triu]), thresh)
    fig = glass_brain_plot(conn, coords, threshold, 'Mode Coherence')
    
    if writeOK:
        fig.savefig(os.path.join(model_dir, 'figures', 'mode_panels', 'mode' + str(mode+1) + '_coh.png'), dpi=300)
        plt.close()
        
    # Store out
    mode_cohs.append([conn, threshold])  # each element of mode_cohs contains connectivity and the threshold
        
#%% Combine panels into one figure

# Create a large figure with 6 panels (1 per mode). Each panel will comprise one row and
# 3 columns (power maps, PSD, connectivity
fig = plt.figure(figsize=(14, 5.5))
subfigs = fig.subfigures(nrows=3, ncols=2, wspace=0.03, hspace=0.05)

# Loop through modes, in desired order
mode_order = [orig_mode_order.index(name) for name in new_mode_order]
panel_dir = os.path.join(model_dir, 'figures', 'mode_panels')

for plot_idx, mode in enumerate(mode_order):

    # Load power map, PSD, and connectivity plot for this mode
    power_fname = os.path.join(model_dir, 'figures', 'mode_panels', 'mode' + str(mode+1) + '_power.png')
    psd_fname = os.path.join(model_dir, 'figures', 'mode_panels', 'mode' + str(mode+1) + '_PSD.png')
    coh_fname = os.path.join(model_dir, 'figures', 'mode_panels', 'mode' + str(mode+1) + '_coh.png')

    power = Image.open(power_fname)
    psd = Image.open(psd_fname)
    coh = Image.open(coh_fname)

    # Crop the power and coh images 
    power = power.crop((0,0, power.width, power.height*0.45))  # removes colourbar and medial views    
    coh = coh.crop((0,0, coh.width, coh.height*0.8))  # removes colourbar

    power = crop_to_content(np.asarray(power.convert('RGB')), pad=5)
    psd   = crop_to_content(np.asarray(psd.convert('RGB')), pad=5)
    coh   = crop_to_content(np.asarray(coh.convert('RGB')), pad=5)
    
    width_ratios = [power.shape[1] / power.shape[0],
                  psd.shape[1]   / psd.shape[0],
                  coh.shape[1]   / coh.shape[0]]

    # Create panel for this mode
    sf = subfigs.flat[plot_idx]
    axs = sf.subplots(nrows=1, ncols=3,
                      width_ratios=width_ratios,
                      gridspec_kw=dict(left=0.01, right=0.99, bottom=0.03, top=0.8, wspace=0.04))


    # Insert into axes
    axs[0].imshow(power)   
    axs[1].imshow(psd)     
    axs[2].imshow(coh)     

    # Hide frames around each image
    axs[0].axis('off')
    axs[1].axis('off')
    axs[2].axis('off')

    # Add coloured frame and left-aligned title for this mode
    sf.add_artist(Rectangle((0.003, 0.006), 0.994, 0.988,
                            transform=sf.transSubfigure,
                            fill=False, edgecolor=colours[mode],
                            linewidth=3))
    sf.suptitle(new_mode_order[plot_idx] + ' Mode', x=0.02, y=0.95, ha='left', fontsize=18)

    
if writeOK:
    fig.savefig(os.path.join(model_dir, 'figures', 'Figure 2'), dpi=300, bbox_inches='tight')


#%% Export source data for Figure 2 (one sheet per mode, in figure order)
src_fname = os.path.join(model_dir, 'figures', 'Figure2_source_data.xlsx')
mode_order = [orig_mode_order.index(name) for name in new_mode_order]
triu = np.triu_indices(len(names), k=1)

def write_block(writer, sheet, df, col, title):
    pd.DataFrame([[title]]).to_excel(writer, sheet_name=sheet, startrow=0, startcol=col,
                                     header=False, index=False)
    df.to_excel(writer, sheet_name=sheet, startrow=1, startcol=col, index=False)

with pd.ExcelWriter(src_fname) as writer:
    for m, mode in enumerate(mode_order):
        sheet = f'{new_mode_order[m]} Mode'

        power_df = pd.DataFrame({'Region': names, 'x': coords[:, 0], 'y': coords[:, 1],
                                 'z': coords[:, 2], 'Power_coefficient_x100': mode_maps[mode]})

        psd_df = pd.DataFrame({'Frequency_Hz': freqs[3:],
                               'Mode_PSD': mode_psds[mode][0],
                               'Static_PSD': mode_psds[mode][1]})

        conn, thr = mode_cohs[mode]
        coh_df = pd.DataFrame({'Region_1': names[triu[0]], 'Region_2': names[triu[1]],
                               'Coherence_4_30Hz': conn[triu],
                               'Displayed': np.abs(conn[triu]) >= thr,
                               }).sort_values('Coherence_4_30Hz', key=np.abs, ascending=False)

        write_block(writer, sheet, power_df, 0, 'Power map')
        write_block(writer, sheet, psd_df, 6, 'PSD')
        write_block(writer, sheet, coh_df, 10,
                    f'Coherence 4-30 Hz (display threshold, top {top_coh}% |coh| = {thr:.4g})')

print(f'Saved {src_fname}')




