import argparse
import matplotlib.pyplot as plt
import pyhepmc
import numpy as np
from typing import List, Tuple

def extract_particle_data(filename: str, verbose: bool = False, max_events: int = None) -> Tuple[List[float], List[float]]:
    """Extract energies and p_T values for final-state particles from a HepMC file."""
    energies: List[float] = []
    pt_values: List[float] = []
    event_count = 0
    try:
        with pyhepmc.open(filename) as reader:
            for event in reader:
                if max_events and event_count >= max_events:
                    break
                if verbose:
                    print(f"Event number: {event.event_number}")
                    print(f"Number of particles: {len(list(event.particles))}")
                    print(f"Number of vertices: {len(list(event.vertices))}")
                for p in event.particles:
                    if p.status == 1:
                        energy = p.momentum.e
                        px = p.momentum.px
                        py = p.momentum.py
                        pt = (px ** 2 + py ** 2) ** 0.5
                        if verbose:
                            print(f"  PID: {p.pid}, E: {energy:.2f}, px: {px:.2f}, py: {py:.2f}, pz: {p.momentum.pz:.2f}, pt: {pt:.2f}")
                        energies.append(energy)
                        pt_values.append(pt)
                event_count += 1
    except Exception as e:
        print(f"Error opening or processing file '{filename}': {e}")
        return [], []  # Return empty lists on error to avoid None
    return energies, pt_values
    
def plot_histograms(energies: List[float], pt_values: List[float], bins: int = 50, save_path: str = None) -> None:
        """Generate detailed histograms and statistics for energies and p_T values, with extensive annotations and summary info."""
        import scipy.stats as stats
    
        fig, axes = plt.subplots(2, 3, figsize=(22, 10))
        plt.subplots_adjust(hspace=0.35, wspace=0.25)
    
        # --- Energy Histogram ---
        n_e, bins_e, patches_e = axes[0, 0].hist(
            energies, bins=bins, color='skyblue', alpha=0.7, density=True, histtype='stepfilled', label='Energies'
        )
        axes[0, 0].set_yscale('log')
        axes[0, 0].set_xlabel('Energy (GeV)', fontsize=12)
        axes[0, 0].set_ylabel('Normalized Count', fontsize=12)
        axes[0, 0].set_title('Final State Particle Energy Distribution', fontsize=14)
        axes[0, 0].grid(True, alpha=0.3)
        # Energy stats
        mean_e = np.mean(energies)
        std_e = np.std(energies)
        median_e = np.median(energies)
        min_e = np.min(energies)
        max_e = np.max(energies)
        skew_e = stats.skew(energies)
        kurt_e = stats.kurtosis(energies)
        axes[0, 0].axvline(mean_e, color='navy', linestyle='--', label=f'Mean: {mean_e:.2f}')
        axes[0, 0].axvline(median_e, color='purple', linestyle=':', label=f'Median: {median_e:.2f}')
        axes[0, 0].legend(fontsize=10)
        axes[1, 0].axis('off')
        axes[1, 0].text(
            0, 0.9,
            f"Energy Stats:\n"
            f"  Mean: {mean_e:.2f} GeV\n"
            f"  Std: {std_e:.2f} GeV\n"
            f"  Median: {median_e:.2f} GeV\n"
            f"  Min: {min_e:.2f} GeV\n"
            f"  Max: {max_e:.2f} GeV\n"
            f"  Skewness: {skew_e:.2f}\n"
            f"  Kurtosis: {kurt_e:.2f}\n"
            f"  Entries: {len(energies)}",
            fontsize=12, va='top'
        )
    
        # --- pT Histogram ---
        n_pt, bins_pt, patches_pt = axes[0, 1].hist(
            pt_values, bins=bins, color='salmon', alpha=0.7, density=True, histtype='stepfilled', label=r'$p_T$'
        )
        axes[0, 1].set_yscale('log')
        axes[0, 1].set_xlabel(r'Transverse Momentum $p_T$ (GeV)', fontsize=12)
        axes[0, 1].set_ylabel('Normalized Count', fontsize=12)
        axes[0, 1].set_title(r'Final State Particle $p_T$ Distribution', fontsize=14)
        axes[0, 1].grid(True, alpha=0.3)
        # pT stats
        mean_pt = np.mean(pt_values)
        std_pt = np.std(pt_values)
        median_pt = np.median(pt_values)
        min_pt = np.min(pt_values)
        max_pt = np.max(pt_values)
        skew_pt = stats.skew(pt_values)
        kurt_pt = stats.kurtosis(pt_values)
        axes[0, 1].axvline(mean_pt, color='darkred', linestyle='--', label=f'Mean: {mean_pt:.2f}')
        axes[0, 1].axvline(median_pt, color='darkgreen', linestyle=':', label=f'Median: {median_pt:.2f}')
        axes[0, 1].legend(fontsize=10)
        axes[1, 1].axis('off')
        axes[1, 1].text(
            0, 0.9,
            f"$p_T$ Stats:\n"
            f"  Mean: {mean_pt:.2f} GeV\n"
            f"  Std: {std_pt:.2f} GeV\n"
            f"  Median: {median_pt:.2f} GeV\n"
            f"  Min: {min_pt:.2f} GeV\n"
            f"  Max: {max_pt:.2f} GeV\n"
            f"  Skewness: {skew_pt:.2f}\n"
            f"  Kurtosis: {kurt_pt:.2f}\n"
            f"  Entries: {len(pt_values)}",
            fontsize=12, va='top'
        )
    
        # --- 2D Histogram: Energy vs pT ---
        hist2d = axes[0, 2].hist2d(
            pt_values, energies, bins=(bins, bins), cmap='viridis', alpha=0.8
        )
        axes[0, 2].set_xlabel(r'$p_T$ (GeV)', fontsize=12)
        axes[0, 2].set_ylabel('Energy (GeV)', fontsize=12)
        axes[0, 2].set_title('Energy vs $p_T$ 2D Distribution', fontsize=14)
        fig.colorbar(hist2d[3], ax=axes[0, 2], label='Counts')
        axes[0, 2].grid(True, alpha=0.3)
        # Correlation
        corr = np.corrcoef(pt_values, energies)[0, 1]
        axes[1, 2].axis('off')
        axes[1, 2].text(
            0, 0.9,
            f"Energy vs $p_T$:\n"
            f"  Pearson correlation: {corr:.3f}\n"
            f"  2D bins: {bins}x{bins}\n"
            f"  Total entries: {len(energies)}",
            fontsize=12, va='top'
        )
    
        plt.suptitle("Detailed Analysis of Final State Particle Kinematics", fontsize=18, y=1.03)
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        plt.show()

def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze HepMC files.")
    parser.add_argument("filename", help="Path to HepMC file")
    parser.add_argument("--verbose", action="store_true", help="Print event and particle details")
    parser.add_argument("--bins", type=int, default=50, help="Number of bins for histograms")
    parser.add_argument("--max-events", type=int, default=None, help="Maximum number of events to process")
    parser.add_argument("--save-plots", type=str, default=None, help="Path to save plots (e.g., plots.png)")
    args = parser.parse_args()

    energies, pt_values = extract_particle_data(args.filename, args.verbose, args.max_events)
    plot_histograms(energies, pt_values, args.bins, args.save_plots)


if __name__ == "__main__":
    main()