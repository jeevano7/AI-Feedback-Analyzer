# filename: generate_paper_graphs.py

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

print("Generating all graphs for the journal paper...")

# --- Graph 1: Dataset Distribution Bar Chart ---

category_counts = {
    'Bug Report': 141,
    'Complaint': 91,
    'Positive Feedback': 41,
    'Question': 40,
    'Feature Request': 40
}

df_counts = pd.DataFrame(list(category_counts.items()), columns=['Category', 'Count']).sort_values('Count', ascending=False)

plt.figure(figsize=(10, 6))
bars = sns.barplot(x='Category', y='Count', data=df_counts, palette='viridis')

for bar in bars.patches:
    bars.annotate(format(bar.get_height(), '.0f'),
                   (bar.get_x() + bar.get_width() / 2,
                    bar.get_height()), ha='center', va='center',
                   size=12, xytext=(0, 8),
                   textcoords='offset points')

plt.title('Distribution of Categories in the Final Labeled Dataset', fontsize=16)
plt.xlabel('Feedback Category', fontsize=12)
plt.ylabel('Number of Examples', fontsize=12)
plt.xticks(rotation=15)
plt.tight_layout()

distribution_chart_path = './results/dataset_distribution.png'
plt.savefig(distribution_chart_path, dpi=300)
print(f"✅ Graph 1/3: Dataset distribution chart saved to '{distribution_chart_path}'")


# --- Graph 2: Final Model Confusion Matrix ---

cm_data = [
    [27, 1, 0, 1, 0],  # Actual: Bug Report
    [4, 16, 0, 0, 0],  # Actual: Complaint
    [0, 0, 9, 0, 0],   # Actual: Feature Request
    [0, 0, 0, 9, 0],   # Actual: Positive Feedback
    [1, 0, 0, 0, 9]    # Actual: Question
]
labels = ['Bug Report', 'Complaint', 'Feature Request', 'Positive Feedback', 'Question']

df_cm = pd.DataFrame(cm_data, index=labels, columns=labels)

plt.figure(figsize=(12, 9))
heatmap = sns.heatmap(df_cm, annot=True, fmt='g', cmap='Blues', annot_kws={"size": 14})

heatmap.set_yticklabels(heatmap.get_yticklabels(), rotation=0, ha='right', fontsize=12)
heatmap.set_xticklabels(heatmap.get_xticklabels(), rotation=30, ha='right', fontsize=12)

plt.title('Confusion Matrix of Final Model Predictions', fontsize=16)
plt.ylabel('Actual Category', fontsize=14)
plt.xlabel('Predicted Category', fontsize=14)
plt.tight_layout()

confusion_matrix_path = './results/final_confusion_matrix_high_res.png'
plt.savefig(confusion_matrix_path, dpi=300)
print(f"✅ Graph 2/3: High-resolution confusion matrix saved to '{confusion_matrix_path}'")


# --- Graph 3: Per-Category Performance Metrics (VIBRANT & ATTRACTIVE) ---

print("\nGenerating per-category performance metrics chart...")

metrics_data = {
    'Category': ['Bug Report', 'Complaint', 'Feature Request', 'Positive Feedback', 'Question'],
    'Precision': [0.84, 0.94, 1.00, 0.90, 1.00],
    'Recall': [0.93, 0.80, 1.00, 1.00, 0.90],
    'F1-Score': [0.89, 0.86, 1.00, 0.95, 0.95]
}

df_metrics = pd.DataFrame(metrics_data)
df_melted = df_metrics.melt(id_vars='Category', var_name='Metric', value_name='Score')

plt.figure(figsize=(14, 8))

# 1. Add a subtle, clean background color to the graph area
ax = plt.gca()
ax.set_facecolor('#f8f9fa')

# 2. Define a bright, highly readable custom color palette
vibrant_palette = ['#1E90FF', '#FF8C00', '#32CD32'] # DodgerBlue, DarkOrange, LimeGreen

# 3. Plot the bars with black edges to make them stand out
ax = sns.barplot(x='Category', y='Score', hue='Metric', data=df_melted, 
                 palette=vibrant_palette, edgecolor='black', linewidth=1.2)

# 4. Add bold, clear numbers on top of the bars
for p in ax.patches:
    ax.annotate(format(p.get_height(), '.2f'), 
                   (p.get_x() + p.get_width() / 2., p.get_height()), 
                   ha = 'center', va = 'center', 
                   xytext = (0, 10), 
                   textcoords = 'offset points',
                   fontsize=11, fontweight='bold', color='#333333')

# 5. Customize the typography and grid
plt.title('Per-Category Performance Metrics on the Test Set', fontsize=18, pad=35, fontweight='bold')
plt.xlabel('Feedback Category', fontsize=14, fontweight='bold', labelpad=15)
plt.ylabel('Score (0.0 to 1.0)', fontsize=14, fontweight='bold', labelpad=15)
plt.ylim(0, 1.15) 
plt.xticks(fontsize=12, fontweight='bold')
plt.yticks(np.arange(0, 1.2, 0.2), fontsize=12)

# 6. Format the legend horizontally at the top
plt.legend(title='Metric Type', fontsize=12, title_fontsize=13, 
           loc='upper center', bbox_to_anchor=(0.5, 1.12), ncol=3, 
           frameon=True, shadow=True, facecolor='white')

plt.grid(axis='y', linestyle='--', alpha=0.6, color='gray')
plt.tight_layout()

# Save the figure
metrics_chart_path = './results/performance_metrics.png'
plt.savefig(metrics_chart_path, dpi=300, bbox_inches='tight')
print(f"✅ Graph 3/3: Colorful Performance metrics chart saved to '{metrics_chart_path}'")

# Finally, show all the plots
plt.show()

print("\nAll graphs have been successfully generated!")