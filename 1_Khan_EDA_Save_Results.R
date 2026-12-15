library(ISLR2)
library(ggplot2)
library(dplyr)
library(tidyr)
library(readr)

set.seed(123)
data("Khan", package = "ISLR2")

# Load and check the data
x_train <- as.matrix(Khan$xtrain)
storage.mode(x_train) <- "double"
colnames(x_train) <- paste0("Gene_", seq_len(ncol(x_train)))

y_train <- factor(Khan$ytrain)
sample_ids <- sprintf("Sample_%02d", seq_len(nrow(x_train)))

stopifnot(nrow(x_train) == length(y_train))
stopifnot(ncol(x_train) == ncol(Khan$xtest))

output_dir <- "Khan_EDA_Results"
plot_dir <- file.path(output_dir, "Plots")
dir.create(plot_dir, recursive = TRUE, showWarnings = FALSE)

# Basic data quality counts (including any missing/non-finite values)
missing_by_gene <- colSums(!is.finite(x_train))
missing_by_sample <- rowSums(!is.finite(x_train))

# The Khan dataset is expected to contain finite predictors. If not,
# stop before PCA rather than silently imputing observations.
if (any(!is.finite(x_train))) {
  qc_missing <- data.frame(
    Gene = colnames(x_train), Nonfinite_Values = missing_by_gene
  )
  write_csv(qc_missing, file.path(output_dir, "Khan_EDA_Nonfinite_Genes.csv"))
  stop("Non-finite gene expression values found; QC file saved. Resolve these before running PCA.")
}

# Dataset overview, class balance and QC tables

gene_sd <- apply(x_train, 2, sd)
gene_var <- gene_sd^2
constant_genes <- sum(gene_sd == 0)

class_counts <- as.data.frame(table(Class = y_train)) |>
  rename(N = Freq) |>
  mutate(Percentage = round(100 * N / sum(N), 2))

sample_summary <- tibble(
  Sample_ID = sample_ids,
  Class = y_train,
  Mean_Expression = rowMeans(x_train),
  Median_Expression = apply(x_train, 1, median),
  SD_Expression = apply(x_train, 1, sd),
  IQR_Expression = apply(x_train, 1, IQR),
  Nonfinite_Genes = missing_by_sample
)

gene_summary <- tibble(
  Gene = colnames(x_train),
  Mean_Expression = colMeans(x_train),
  SD_Expression = gene_sd,
  Variance = gene_var,
  Minimum_Expression = apply(x_train, 2, min),
  Maximum_Expression = apply(x_train, 2, max),
  Nonfinite_Samples = missing_by_gene,
  Constant_Gene = (gene_sd == 0)
) |>
  arrange(desc(Variance))

overview <- tibble(
  Metric = c(
    "Training observations", "Held-out test observations (not analyzed)",
    "Number of gene predictors", "Predictors per training observation (p/n)",
    "Number of tumour classes", "Non-finite training expression cells", "Constant training genes",
    "Majority-class fraction in training"
  ),
  Value = as.character(c(
    nrow(x_train), nrow(Khan$xtest), ncol(x_train),
    round(ncol(x_train) / nrow(x_train), 2), nlevels(y_train),
    sum(!is.finite(x_train)), constant_genes,
    round(max(prop.table(table(y_train))), 4)
  )),
  Interpretation = c(
    "Number of samples available to model training and internal CV",
    "Reserved for final evaluation; not included in training EDA",
    "High-dimensional predictor count (p)",
    "Ratio quantifying p >> n high dimensionality",
    "Number of possible outcome classes",
    "Missing, infinite, or NaN values among training gene measurements",
    "Genes with no observed variation among training samples",
    "Reference accuracy of always predicting the most common class"
  )
)

# Exploratory PCA

keep <- is.finite(gene_sd) & gene_sd > 0
pca <- prcomp(x_train[, keep, drop = FALSE],
              center = TRUE, scale. = TRUE)

explained_pct <- 100 * pca$sdev^2 / sum(pca$sdev^2)
pca_variance <- tibble(
  PC = seq_along(explained_pct),
  Variance_Explained_Percent = explained_pct,
  Cumulative_Variance_Percent = cumsum(explained_pct)
)

pca_scores <- tibble(
  Sample_ID = sample_ids,
  Class = y_train,
  PC1 = pca$x[, 1],
  PC2 = pca$x[, 2]
)

# Top genes selected by *variance only* for EXPLORATORY plots;
# these are not a fitted classifier or a CV feature-selection step.
top_n_heatmap <- min(30, nrow(gene_summary))
top_genes <- gene_summary$Gene[seq_len(top_n_heatmap)]
top6_genes <- top_genes[seq_len(min(6, length(top_genes)))]

sample_order <- order(y_train, sample_ids)
ordered_sample_ids <- sample_ids[sample_order]

# Long-format data for boxplots and heatmap
long_top6 <- as.data.frame(x_train[, top6_genes, drop = FALSE]) |>
  mutate(Sample_ID = sample_ids, Class = y_train) |>
  pivot_longer(cols = all_of(top6_genes),
               names_to = "Gene", values_to = "Expression")

# Standardize each gene across training samples for visual display.
# This only affects the heatmap colors, not model inputs.
heatmap_scaled <- scale(x_train[, top_genes, drop = FALSE])
heatmap_data <- as.data.frame(heatmap_scaled) |>
  mutate(Sample_ID = sample_ids, Class = y_train) |>
  pivot_longer(cols = all_of(top_genes),
               names_to = "Gene", values_to = "Standardized_Expression") |>
  mutate(
    Sample_ID = factor(Sample_ID, levels = ordered_sample_ids),
    Gene = factor(Gene, levels = rev(top_genes))
  )

# Samples are compared across their full gene-expression profiles.
# This is descriptive similarity, not a prediction accuracy measure.
sample_cor <- cor(t(x_train[, keep, drop = FALSE]))
dimnames(sample_cor) <- list(sample_ids, sample_ids)
cor_data <- as.data.frame(as.table(sample_cor)) |>
  rename(Sample_1 = Var1, Sample_2 = Var2, Correlation = Freq) |>
  mutate(
    Sample_1 = factor(Sample_1, levels = ordered_sample_ids),
    Sample_2 = factor(Sample_2, levels = rev(ordered_sample_ids))
  )

# EDA plots

plot_class <- ggplot(class_counts, aes(x = Class, y = N, fill = Class)) +
  geom_col(width = 0.65) +
  geom_text(aes(label = paste0(N, " (", Percentage, "%)")),
            vjust = -0.35, size = 3.5) +
  expand_limits(y = max(class_counts$N) * 1.15) +
  labs(title = "Khan: Training Class Distribution",
       x = "Tumour Class", y = "Number of Training Samples") +
  theme_minimal() + theme(legend.position = "none")

plot_sample_qc <- ggplot(sample_summary,
                        aes(x = Class, y = Median_Expression, color = Class)) +
  geom_boxplot(outlier.shape = NA) +
  geom_jitter(width = 0.12, height = 0, alpha = 0.7) +
  labs(title = "Khan: Sample Median Gene Expression",
       subtitle = "QC: each point is one training sample",
       x = "Tumour Class", y = "Median Expression Across Genes") +
  theme_minimal() + theme(legend.position = "none")

plot_gene_variance <- ggplot(gene_summary,
                            aes(x = log10(pmax(Variance, 1e-12)))) +
  geom_histogram(bins = 45, fill = "steelblue", color = "white") +
  labs(title = "Khan: Distribution of Gene Variability",
       x = "log10(Gene Variance), floored at 1e-12", y = "Number of Genes") +
  theme_minimal()

# Draw a reproducible sample of expression cells rather than all 145k values.
all_expression <- as.vector(x_train)
set.seed(123)
expression_sample <- sample(all_expression,
                            size = min(length(all_expression), 50000L))
plot_expression <- ggplot(tibble(Expression = expression_sample),
                          aes(x = Expression)) +
  geom_histogram(bins = 55, fill = "steelblue", color = "white") +
  labs(title = "Khan: Training Gene-Expression Distribution",
       subtitle = "Up to 50,000 randomly sampled training expression measurements",
       x = "Gene Expression", y = "Count") +
  theme_minimal()

plot_scree <- ggplot(pca_variance |> filter(PC <= 15),
                     aes(x = PC, y = Variance_Explained_Percent)) +
  geom_col(fill = "steelblue") +
  geom_point() +
  scale_x_continuous(breaks = 1:15) +
  labs(title = "PCA: Variance Explained (Training Only)",
       x = "Principal Component", y = "Explained Variance (%)") +
  theme_minimal()

plot_cumulative <- ggplot(pca_variance,
                          aes(x = PC, y = Cumulative_Variance_Percent)) +
  geom_line(color = "steelblue") + geom_point(size = 1.1) +
  geom_hline(yintercept = 90, linetype = "dashed", color = "gray45") +
  labs(title = "PCA: Cumulative Variance Explained",
       x = "Number of Principal Components", y = "Cumulative Variance (%)") +
  theme_minimal()

plot_pc12 <- ggplot(pca_scores, aes(x = PC1, y = PC2, color = Class)) +
  geom_point(size = 2.8, alpha = 0.9) +
  labs(title = "Khan: First Two Principal Components",
       subtitle = "Training samples only; PCA uses no class labels",
       x = sprintf("PC1 (%.1f%%)", explained_pct[1]),
       y = sprintf("PC2 (%.1f%%)", explained_pct[2])) +
  theme_minimal()

plot_top6 <- ggplot(long_top6, aes(x = Class, y = Expression, fill = Class)) +
  geom_boxplot(outlier.alpha = 0.5) +
  facet_wrap(~Gene, scales = "free_y", ncol = 3) +
  labs(title = "Khan: Six Most Variable Genes by Tumour Class",
       subtitle = "Genes ranked by training-set variance, not by class association",
       x = "Tumour Class", y = "Gene Expression") +
  theme_minimal() + theme(legend.position = "none")

plot_heatmap <- ggplot(heatmap_data,
                       aes(x = Sample_ID, y = Gene, fill = Standardized_Expression)) +
  geom_tile() +
  facet_grid(~Class, scales = "free_x", space = "free_x") +
  scale_fill_gradient2(low = "#2166ac", mid = "white", high = "#b2182b",
                       midpoint = 0) +
  labs(title = "Khan: Top 30 Variable Genes (Training Only)",
       subtitle = "Rows: genes; columns: training samples grouped by tumour class",
       x = "Training Samples", y = "Gene", fill = "Gene-wise Z") +
  theme_minimal() +
  theme(axis.text.x = element_blank(), axis.ticks.x = element_blank(),
        panel.grid = element_blank())

plot_correlation <- ggplot(cor_data,
                           aes(x = Sample_1, y = Sample_2, fill = Correlation)) +
  geom_tile() +
  scale_fill_gradient2(low = "#2166ac", mid = "white", high = "#b2182b",
                       midpoint = 0, limits = c(-1, 1)) +
  coord_equal() +
  labs(title = "Khan: Training-Sample Correlation Heatmap",
       subtitle = "Samples grouped by tumour class on both axes",
       x = "Training Samples", y = "Training Samples",
       fill = "Correlation") +
  theme_minimal() +
  theme(axis.text = element_blank(), axis.ticks = element_blank(),
        panel.grid = element_blank())

plots <- list(
  Khan_Class_Distribution = plot_class,
  Khan_Sample_Median_Expression = plot_sample_qc,
  Khan_Gene_Variance_Distribution = plot_gene_variance,
  Khan_Expression_Distribution = plot_expression,
  Khan_PCA_Scree = plot_scree,
  Khan_PCA_Cumulative_Variance = plot_cumulative,
  Khan_PCA_PC1_PC2 = plot_pc12,
  Khan_Top6_Genes_By_Class = plot_top6,
  Khan_Top30_Variable_Genes_Heatmap = plot_heatmap,
  Khan_Sample_Correlation_Heatmap = plot_correlation
)

# Save files

# Khan_EDA_Overview.csv: n, p, number of classes, missingness,
#   constant gene count and majority-class baseline.
write_csv(overview, file.path(output_dir, "Khan_EDA_Overview.csv"))

# Khan_EDA_Class_Distribution.csv: class counts and percentages.
write_csv(class_counts,
          file.path(output_dir, "Khan_EDA_Class_Distribution.csv"))

# Khan_EDA_Sample_QC.csv: class, median, mean, SD, IQR, missing per sample.
write_csv(sample_summary,
          file.path(output_dir, "Khan_EDA_Sample_QC.csv"))

# Khan_EDA_Gene_Summary.csv: descriptive statistics of all 2308 genes.
write_csv(gene_summary,
          file.path(output_dir, "Khan_EDA_Gene_Summary.csv"))

# Khan_EDA_PCA_Variance.csv: % variance and cumulative % per PC.
write_csv(pca_variance,
          file.path(output_dir, "Khan_EDA_PCA_Variance.csv"))

# Khan_EDA_PCA_Training_Scores.csv: sample PC1 and PC2 coordinates.
write_csv(pca_scores,
          file.path(output_dir, "Khan_EDA_PCA_Training_Scores.csv"))

# Khan_EDA_Top30_Variable_Genes.csv: training-only top variable genes.
write_csv(gene_summary |> slice_head(n = top_n_heatmap),
          file.path(output_dir, "Khan_EDA_Top30_Variable_Genes.csv"))

# Khan_EDA_Sample_Correlations.csv: correlation between each pair
# of training-sample expression profiles (descriptive only).
write_csv(cor_data |> mutate(
  Sample_1 = as.character(Sample_1),
  Sample_2 = as.character(Sample_2)
), file.path(output_dir, "Khan_EDA_Sample_Correlations.csv"))

# Save plots

for (plot_name in names(plots)) {
  print(plots[[plot_name]])
  ggsave(filename = file.path(plot_dir, paste0(plot_name, ".png")),
         plot = plots[[plot_name]], width = 9, height = 6, dpi = 300)
  ggsave(filename = file.path(plot_dir, paste0(plot_name, ".pdf")),
         plot = plots[[plot_name]], width = 9, height = 6)
}

# Create file guide
csv_descriptions <- c(
  Khan_EDA_Overview.csv = "Dataset dimensions, missingness, constant genes and majority-class baseline",
  Khan_EDA_Class_Distribution.csv = "Number and percentage of training observations in each cancer class",
  Khan_EDA_Sample_QC.csv = "Per-sample expression median, mean, SD, IQR and missingness",
  Khan_EDA_Gene_Summary.csv = "Per-gene mean, SD, variance, range and missingness, sorted by variance",
  Khan_EDA_PCA_Variance.csv = "PCA variance explained and cumulative variance for each component",
  Khan_EDA_PCA_Training_Scores.csv = "PC1 and PC2 coordinates for training observations and their classes",
  Khan_EDA_Top30_Variable_Genes.csv = "The 30 genes with the largest training-set variance",
  Khan_EDA_Sample_Correlations.csv = "Pairwise correlations of all 63 training-sample gene-expression profiles",
  Khan_EDA_Output_Guide.csv = "Index explaining the contents of every exported file",
  Khan_EDA_All_Results.rds = "Backup containing QC tables, PCA and EDA statistics",
  Khan_EDA_Session_Info.txt = "R and installed package versions used to run this analysis"
)

plot_descriptions <- c(
  Khan_Class_Distribution = "Counts and proportions of the four training classes",
  Khan_Sample_Median_Expression = "Between-sample expression QC by class",
  Khan_Gene_Variance_Distribution = "Spread of gene-level variances across predictors",
  Khan_Expression_Distribution = "Overall expression distribution (reproducible 50k-cell sample)",
  Khan_PCA_Scree = "Variance explained by the first 15 PCs",
  Khan_PCA_Cumulative_Variance = "Total variance explained as components are added",
  Khan_PCA_PC1_PC2 = "Training PCA scatterplot colored by tumour class",
  Khan_Top6_Genes_By_Class = "Expression boxplots for six highest-variance genes",
  Khan_Top30_Variable_Genes_Heatmap = "Standardized expression heatmap for top 30 variable genes",
  Khan_Sample_Correlation_Heatmap = "Pairwise similarities between training samples"
)

csv_guide <- tibble(
  File = names(csv_descriptions),
  Type = if_else(grepl("\\.csv$", names(csv_descriptions)), "CSV", "Other"),
  Description = unname(csv_descriptions)
)
plot_guide <- tibble(
  File = paste0("Plots/", names(plot_descriptions), ".png (and .pdf)"),
  Type = "Plot",
  Description = unname(plot_descriptions)
)
output_guide <- bind_rows(csv_guide, plot_guide)
write_csv(output_guide,
          file.path(output_dir, "Khan_EDA_Output_Guide.csv"))

# Save and rds backup

saveRDS(list(
  overview = overview,
  class_counts = class_counts,
  sample_summary = sample_summary,
  gene_summary = gene_summary,
  pca = pca,
  pca_variance = pca_variance,
  pca_scores = pca_scores,
  top_variable_genes = top_genes,
  output_guide = output_guide
), file.path(output_dir, "Khan_EDA_All_Results.rds"))

writeLines(capture.output(sessionInfo()),
           file.path(output_dir, "Khan_EDA_Session_Info.txt"))

cat("\nKhan EDA outputs saved in:\n", normalizePath(output_dir), "\n")
cat("\nOpen Khan_EDA_Output_Guide.csv to see what each file contains.\n")
cat("Important: do not reuse top-gene rankings outside CV for model fitting.\n")

