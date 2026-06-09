"""Feature monitoring and statistics.

Provides utilities to compute and track feature statistics,
detect anomalies, and monitor feature quality.
"""
from typing import Dict, Optional
import pandas as pd
import numpy as np


class FeatureMonitor:
    """Monitor feature statistics and quality."""
    
    @staticmethod
    def compute_feature_stats(features_df: pd.DataFrame) -> Dict[str, Dict[str, float]]:
        """Compute statistics for each feature.
        
        Args:
            features_df: DataFrame with computed features.
        
        Returns:
            Dictionary mapping feature_name -> {mean, std, min, max, median, missing_pct}
        """
        stats = {}
        for col in features_df.columns:
            col_data = features_df[col]
            stats[col] = {
                'mean': float(col_data.mean()),
                'std': float(col_data.std()),
                'min': float(col_data.min()),
                'max': float(col_data.max()),
                'median': float(col_data.median()),
                'missing_pct': float(col_data.isna().sum() / len(col_data) * 100),
                'finite_pct': float(np.isfinite(col_data).sum() / len(col_data) * 100),
            }
        return stats
    
    @staticmethod
    def print_feature_stats(features_df: pd.DataFrame) -> None:
        """Pretty-print feature statistics.
        
        Args:
            features_df: DataFrame with computed features.
        """
        stats = FeatureMonitor.compute_feature_stats(features_df)
        
        print("\n" + "="*100)
        print("FEATURE STATISTICS")
        print("="*100)
        print(f"{'Feature':<25} {'Mean':>12} {'Std':>12} {'Min':>12} {'Max':>12} {'Missing%':>10}")
        print("-"*100)
        
        for feature, stat in stats.items():
            print(
                f"{feature:<25} {stat['mean']:>12.4f} {stat['std']:>12.4f} "
                f"{stat['min']:>12.4f} {stat['max']:>12.4f} {stat['missing_pct']:>10.2f}%"
            )
        print("="*100 + "\n")
    
    @staticmethod
    def detect_anomalies(features_df: pd.DataFrame, std_threshold: float = 3.0) -> Dict[str, list]:
        """Detect anomalous feature values using z-score.
        
        Args:
            features_df: DataFrame with computed features.
            std_threshold: Z-score threshold for anomaly (default 3 = 99.7% confidence).
        
        Returns:
            Dictionary mapping feature_name -> [list of anomalous row indices]
        """
        anomalies = {}
        
        for col in features_df.columns:
            if col == 'missing_mask':
                continue  # Skip binary mask
            
            col_data = features_df[col]
            mean = col_data.mean()
            std = col_data.std()
            
            if std == 0:
                continue  # Skip constant features
            
            z_scores = np.abs((col_data - mean) / std)
            anomaly_indices = np.where(z_scores > std_threshold)[0]
            
            if len(anomaly_indices) > 0:
                anomalies[col] = anomaly_indices.tolist()
        
        return anomalies
    
    @staticmethod
    def feature_correlation_summary(features_df: pd.DataFrame, top_n: int = 10) -> pd.DataFrame:
        """Compute pairwise feature correlations and return top correlated pairs.
        
        Args:
            features_df: DataFrame with computed features.
            top_n: Number of top correlations to return.
        
        Returns:
            DataFrame with columns [feature1, feature2, correlation]
        """
        # Exclude non-numeric columns
        numeric_df = features_df.select_dtypes(include=[np.number])
        
        corr_matrix = numeric_df.corr()
        
        # Extract upper triangle (avoid duplicates)
        corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                val = float(corr_matrix.iloc[i, j])  # type: ignore
                corr_pairs.append({
                    'feature1': corr_matrix.columns[i],
                    'feature2': corr_matrix.columns[j],
                    'correlation': abs(val),
                })
        
        corr_df = pd.DataFrame(corr_pairs).sort_values('correlation', ascending=False)
        return corr_df.head(top_n)


def generate_feature_report(
    features_df: pd.DataFrame,
    output_path: Optional[str] = None,
) -> str:
    """Generate a comprehensive feature quality report.
    
    Args:
        features_df: DataFrame with computed features.
        output_path: Optional path to save report as text file.
    
    Returns:
        Report as formatted string.
    """
    report = []
    report.append("="*100)
    report.append("NUMERICAL FEATURES QUALITY REPORT")
    report.append("="*100)
    report.append(f"\nDataset shape: {features_df.shape}")
    report.append(f"Date range: {features_df.index[0]} to {features_df.index[-1]}")
    
    # Statistics
    report.append("\n" + "-"*100)
    report.append("FEATURE STATISTICS")
    report.append("-"*100)
    
    stats = FeatureMonitor.compute_feature_stats(features_df)
    for feature, stat in stats.items():
        report.append(
            f"{feature:<25} | Mean: {stat['mean']:>10.4f} Std: {stat['std']:>10.4f} "
            f"| Range: [{stat['min']:>10.4f}, {stat['max']:>10.4f}] | Missing: {stat['missing_pct']:.2f}%"
        )
    
    # Anomalies
    report.append("\n" + "-"*100)
    report.append("ANOMALY DETECTION (3-sigma)")
    report.append("-"*100)
    
    anomalies = FeatureMonitor.detect_anomalies(features_df)
    if anomalies:
        for feature, indices in anomalies.items():
            report.append(f"{feature}: {len(indices)} anomalies at rows {indices[:5]}{'...' if len(indices) > 5 else ''}")
    else:
        report.append("No significant anomalies detected.")
    
    # Correlations
    report.append("\n" + "-"*100)
    report.append("TOP 5 CORRELATED FEATURE PAIRS")
    report.append("-"*100)
    
    corr_summary = FeatureMonitor.feature_correlation_summary(features_df, top_n=5)
    for _, row in corr_summary.iterrows():
        report.append(f"{row['feature1']:<25} <-> {row['feature2']:<25} | r={row['correlation']:.4f}")
    
    report.append("\n" + "="*100)
    
    report_text = "\n".join(report)
    
    if output_path:
        import os
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, 'w') as f:
            f.write(report_text)
    
    return report_text
