import matplotlib.pyplot as plt
import numpy as np

def plot_tcn_receptive_field(kernel_size, num_layers, dilation_base=2):
    """
    Calculates and visualizes the growth of a TCN receptive field.

    Args:
        kernel_size (int): The size of the convolution kernel (k).
        num_layers (int): The total number of dilated layers (L).
        dilation_base (int): The base for exponential dilation growth (usually 2).
    """
    
    dilations = [dilation_base**i for i in range(num_layers)]
    
    # --- Calculation ---
    # Formula: R_final = 1 + sum[(k-1) * d_i] for all layers i
    receptive_field_growth = [1]
    current_rf = 1
    for d in dilations:
        # Add the contribution of this layer to the total receptive field
        added_field = (kernel_size - 1) * d
        current_rf += added_field
        receptive_field_growth.append(current_rf)

    final_rf = receptive_field_growth[-1]

    # --- Visualization ---
    plt.figure(figsize=(10, 6))
    
    layers = np.arange(len(receptive_field_growth))
    
    # Plotting the growth curves
    plt.plot(layers, receptive_field_growth, marker='o', color='#18a488', linewidth=3, markersize=10, label='Cumulative Receptive Field')
    plt.fill_between(layers, receptive_field_growth, color='#18a488', alpha=0.2)
    
    # Add individual dilation steps
    for i, (layer_idx, rf, dilation) in enumerate(zip(layers[1:], receptive_field_growth[1:], dilations)):
        plt.annotate(f'+{(kernel_size-1)*dilation} steps\n(Dilation={dilation})', 
                     xy=(layer_idx, rf), 
                     xytext=(layer_idx - 0.5, rf + (final_rf * 0.05)),
                     arrowprops=dict(arrowstyle='->', color='#555', lw=1),
                     ha='center', fontsize=9, color='#333')

    # Formatting
    plt.title(f'TCN Receptive Field Growth\nFinal RF: {final_rf} Timesteps', fontsize=16, fontweight='bold')
    plt.xlabel('Network Depth (Layer Index)', fontsize=12)
    plt.ylabel('Receptive Field Size (Timesteps into Past)', fontsize=12)
    plt.xticks(layers, ['Input'] + [f'Layer {i+1}' for i in range(num_layers)])
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.ylim(0, final_rf * 1.2)
    
    print(f"\n--- TCN Architecture Summary ---")
    print(f"Kernel Size: {kernel_size}")
    print(f"Layers: {num_layers}")
    print(f"Dilation Base: {dilation_base}")
    print(f"-"*32)
    print(f"FINAL RECEPTIVE FIELD: {final_rf} timesteps")
    print(f"With hourly data, this model sees back: {final_rf} hours ({final_rf/24:.1f} days)")
    print(f"-"*32)

    plt.tight_layout()
    plt.show()



YOUR_KERNEL_SIZE = 3      # e.g., The filter size 'k'
YOUR_NUMBER_OF_LAYERS = 3 # e.g., How many stacks of dilated convolutions per block
DILATION_BASE = 2         # Typically 2 ( dilations: 1, 2, 4, 8...)

# Run the visualization
plot_tcn_receptive_field(YOUR_KERNEL_SIZE, YOUR_NUMBER_OF_LAYERS, DILATION_BASE)