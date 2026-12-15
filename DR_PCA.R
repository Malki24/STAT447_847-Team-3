# AI-assisted: ChatGPT (GPT-6) — verified by running the code, checking
# the cross-validation results, confirming the selected number of
# principal components, and evaluating the final model using the
# independent test dataset and confusion matrix.

library(ISLR2)
library(tidymodels)
library(ggplot2)

data(Khan)

set.seed(123)

# Prepare training and test datasets
train <- as.data.frame(Khan$xtrain)
test <- as.data.frame(Khan$xtest)

names(train) <- paste0("gene_", seq_len(ncol(train)))
names(test) <- names(train)

# Response for cancer classes
train$Class <- factor(Khan$ytrain)
test$Class <- factor(Khan$ytest,
                     levels = levels(train$Class))


# 1. Exploratory PCA analysis (Scree Plot)

# Extract gene-expression predictors
x_train <- as.matrix(
  train[, setdiff(names(train), "Class"), drop = FALSE]
)

# Remove constant predictors
keep <- apply(x_train, 2, sd) > 0
x_train <- x_train[, keep, drop = FALSE]

# Perform PCA
pca_model <- prcomp(
  x_train,
  center = TRUE,
  scale. = TRUE
)

# Calculate proportion of variance explained
variance_explained <- pca_model$sdev^2 /
  sum(pca_model$sdev^2)

# Calculate cumulative variance explained
cumulative_variance <- cumsum(variance_explained)

# Prepare scree plot data
scree_data <- data.frame(
  PC = seq_along(variance_explained),
  Variance = variance_explained,
  Cumulative = cumulative_variance
)

# Scree plot
p_scree <- ggplot(scree_data, aes(x = PC, y = Variance)) +
  geom_line() +
  geom_point() +
  labs(
    title = "Scree Plot",
    x = "Principal Component",
    y = "Proportion of Variance Explained"
  ) +
  theme_minimal()

# Cross Validation

set.seed(123)

folds <- vfold_cv(
  train,
  v = 5,
  repeats = 5,
  strata = Class
)

# PCA and classification method
pca_recipe <- recipe(Class ~ ., data = train) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_predictors()) %>%
  step_pca(all_predictors(), num_comp = tune())

pca_model <- multinom_reg() %>%
  set_engine("nnet", trace = FALSE) %>%
  set_mode("classification")

pca_workflow <- workflow() %>%
  add_recipe(pca_recipe) %>%
  add_model(pca_model)

# Evaluate different numbers of components

pca_grid <- tibble(
  num_comp = 1:20
)

set.seed(123)

pca_results <- tune_grid(
  pca_workflow,
  resamples = folds,
  grid = pca_grid,
  metrics = metric_set(accuracy),
  control = control_grid(save_pred = TRUE)
)

# cross validation accuracy

pca_summary <- collect_metrics(pca_results)

p_cv <- ggplot(pca_summary,
       aes(x = num_comp, y = mean)) +
  geom_line() +
  geom_point(size = 2) +
  geom_errorbar(
    aes(
      ymin = mean - std_err,
      ymax = mean + std_err
    ),
    width = 0.3
  ) +
  labs(
    title = "CV Accuracy for PCA",
    x = "Number of Principal Components",
    y = "Mean CV Accuracy"
  ) +
  theme_minimal()

# optimal number of components

best_pca <- select_best(
  pca_results,
  metric = "accuracy"
)

best_pca

pca_summary %>%
  arrange(desc(mean))

# Final model

final_pca <- finalize_workflow(
  pca_workflow,
  best_pca
) |>
  fit(data = train)

# independent test evaluation

# Predict test observations
test_predictions <- bind_cols(
  test[, "Class", drop = FALSE],
  predict(final_pca, new_data = test)
)

# Test accuracy
accuracy(
  test_predictions,
  truth = Class,
  estimate = .pred_class
)

# Confusion matrix
cm <- conf_mat(
  test_predictions,
  truth = Class,
  estimate = .pred_class
)

print(cm)

# Plots

# Cross-validation accuracy vs. number of principal components

# Extract CV results
pca_summary <- collect_metrics(pca_results)

# View results
pca_summary


# Plot CV accuracy against the number of components
ggplot(pca_summary,
       aes(x = num_comp, y = mean)) +
  geom_line() +
  geom_point(size = 2) +
  geom_errorbar(
    aes(
      ymin = mean - std_err,
      ymax = mean + std_err
    ),
    width = 0.3
  ) +
  labs(
    title = "Cross-Validation Accuracy for PCA",
    x = "Number of Principal Components",
    y = "Mean Cross-Validation Accuracy"
  ) +
  scale_x_continuous(breaks = 1:20) +
  theme_minimal()

# Highlight the optimal number of components
best_pca <- select_best(
  pca_results,
  metric = "accuracy"
)

best_num <- best_pca$num_comp

p_cv_best  <- ggplot(pca_summary,
       aes(x = num_comp, y = mean)) +
  geom_line() +
  geom_point(size = 2) +
  geom_errorbar(
    aes(
      ymin = mean - std_err,
      ymax = mean + std_err
    ),
    width = 0.3
  ) +
  geom_vline(
    xintercept = best_num,
    linetype = "dashed"
  ) +
  labs(
    title = "Cross-Validation Accuracy for PCA",
    subtitle = paste("Optimal number of components:", best_num),
    x = "Number of Principal Components",
    y = "Mean Cross-Validation Accuracy"
  ) +
  scale_x_continuous(breaks = 1:20) +
  theme_minimal()

# Confusion matrix

# Confusion matrix
cm <- conf_mat(
  test_predictions,
  truth = Class,
  estimate = .pred_class
)

# Convert confusion matrix to data frame
confusion_data <- as.data.frame(cm$table)

colnames(confusion_data) <- c(
  "Actual",
  "Predicted",
  "Freq"
)

# Heat map
p_pca <- ggplot(confusion_data,
                aes(x = Predicted, y = Actual, fill = Freq)) +
  geom_tile(color = "white", linewidth = 1) +
  geom_text(aes(label = Freq), size = 6) +
  scale_fill_gradient(
    low = "white",
    high = "steelblue"
  ) +
  labs(
    title = "Confusion Matrix - PCA Independent Test Data",
    x = "Predicted Class",
    y = "Actual Class",
    fill = "Count"
  ) +
  theme_minimal(base_size = 13) +
  theme(
    plot.title = element_text(hjust = 0.5),
    axis.text = element_text(size = 11),
    panel.grid = element_blank()
  )

p_pca

# Save plots

# Save plots as high-resolution PNG files

ggsave(
  "PCA_Outputs/Scree_Plot.png",
  plot = p_scree,
  width = 7,
  height = 5,
  dpi = 300
)

ggsave(
  "PCA_Outputs/PCA_CV_Accuracy.png",
  plot = p_cv,
  width = 7,
  height = 5,
  dpi = 300
)

ggsave(
  "PCA_Outputs/PCA_CV_Accuracy_Optimal.png",
  plot = p_cv_best,
  width = 7,
  height = 5,
  dpi = 300
)

ggsave(
  "PCA_Outputs/PCA_Confusion_Matrix.png",
  plot = p_pca,
  width = 7,
  height = 6,
  dpi = 300
)

# save results

# Variance explained by each principal component
write.csv(
  scree_data,
  "PCA_Outputs/PCA_Variance_Explained.csv"
)

# Cross-validation results
write.csv(
  pca_summary,
  "PCA_Outputs/PCA_CV_Results.csv"
)

# Selected optimal number of components
write.csv(
  best_pca,
  "PCA_Outputs/PCA_Best_Components.csv"
)

# Independent test accuracy
test_accuracy <- accuracy(
  test_predictions,
  truth = Class,
  estimate = .pred_class
)

write.csv(
  test_accuracy,
  "PCA_Outputs/PCA_Test_Accuracy.csv"
)

# Confusion matrix
write.csv(
  as.data.frame(cm$table),
  "PCA_Outputs/PCA_Confusion_Matrix.csv"
)

# Independent test predictions
write.csv(
  test_predictions,
  "PCA_Outputs/PCA_Test_Predictions.csv"
)

# Save the fitted model and other R objects
# Save final fitted model
saveRDS(
  final_pca,
  "PCA_Outputs/PCA_Final_Model.rds"
)

# Save the complete tuning results
saveRDS(
  pca_results,
  "PCA_Outputs/PCA_CV_Tuning_Results.rds"
)

# Save all important analysis objects together
saveRDS(
  list(
    scree_data = scree_data,
    pca_summary = pca_summary,
    best_pca = best_pca,
    test_predictions = test_predictions,
    test_accuracy = test_accuracy,
    confusion_matrix = cm
  ),
  "PCA_Outputs/PCA_Analysis_Results.rds"
)

# save cross-validation predictions

pca_cv_predictions <- collect_predictions(pca_results)

write.csv(
  pca_cv_predictions,
  "PCA_Outputs/PCA_CV_Predictions.csv"
)
