# AI-assisted: ChatGPT (GPT-6) — verified by running the code,
# checking the repeated cross-validation results, confirming the
# selected number of PLS components, and evaluating the final model
# using independent test-set predictions, performance metrics, and
# the confusion matrix.

library(mixOmics)
library(nnet)
library(tidymodels)
library(dplyr)
library(purrr)
library(rsample)
library(ISLR2)
library(ggplot2)

set.seed(123)

# Prepare the khan dataset
data(Khan)

# Prepare training and test datasets
train <- as.data.frame(Khan$xtrain)
test <- as.data.frame(Khan$xtest)

names(train) <- paste0("gene_", seq_len(ncol(train)))
names(test) <- names(train)

# Response for cancer classes
train$Class <- factor(Khan$ytrain)

test$Class <- factor(
  Khan$ytest,
  levels = levels(train$Class)
)

# Repeated CV
set.seed(123)

folds <- vfold_cv(
  train,
  v = 5,
  repeats = 5,
  strata = Class
)

ncomp_grid <- 1:20

gene_cols <- setdiff(names(train), "Class")

# PLS-DA + multinomial regression within CV

cv_results <- map_dfr(
  seq_len(nrow(folds)),
  function(i) {
    
    analysis_data <- analysis(folds$splits[[i]])
    assessment_data <- assessment(folds$splits[[i]])
    
    # Extract predictors
    X_train <- as.matrix(
      analysis_data[, gene_cols]
    )
    
    X_valid <- as.matrix(
      assessment_data[, gene_cols]
    )
    
    Y_train <- droplevels(analysis_data$Class)
    
    # Remove zero-variance predictors
    keep <- apply(X_train, 2, sd) > 0
    
    X_train <- X_train[, keep, drop = FALSE]
    X_valid <- X_valid[, keep, drop = FALSE]
    
    # Standardize using analysis data only
    center <- colMeans(X_train)
    scale_values <- apply(X_train, 2, sd)
    
    X_train <- scale(
      X_train,
      center = center,
      scale = scale_values
    )
    
    X_valid <- scale(
      X_valid,
      center = center,
      scale = scale_values
    )
    
    # Fit PLS-DA
    pls_fit <- plsda(
      X_train,
      Y_train,
      ncomp = max(ncomp_grid),
      scale = FALSE
    )
    
    # Extract training PLS scores
    train_scores <- as.data.frame(
      pls_fit$variates$X
    )
    
    # Project validation observations
    valid_scores <- predict(
      pls_fit,
      newdata = X_valid
    )$variates
    
    valid_scores <- as.data.frame(valid_scores)
    
    # Assign consistent component names
    component_names <- paste0(
      "comp", seq_len(ncol(train_scores))
    )
    
    names(train_scores) <- component_names
    names(valid_scores) <- component_names
    
    train_scores$Class <- Y_train
    
    # Evaluate different component numbers
    map_dfr(ncomp_grid, function(k) {
      
      selected_train <- train_scores[
        , c(paste0("comp", 1:k), "Class")
      ]
      
      selected_valid <- valid_scores[
        , paste0("comp", 1:k),
        drop = FALSE
      ]
      
      # Fit multinomial logistic regression
      model <- multinom(
        Class ~ .,
        data = selected_train,
        trace = FALSE,
        maxit = 1000
      )
      
      # Predict validation classes
      predictions <- predict(
        model,
        newdata = selected_valid
      )
      
      tibble(
        Fold = i,
        Repeat = folds$id[i],
        Components = k,
        Accuracy = mean(
          predictions == assessment_data$Class
        )
      )
    })
  }
)

# Summarize cross-validation results
cv_summary <- cv_results |>
  group_by(Components) |>
  summarise(
    Mean_Accuracy = mean(Accuracy),
    SD_Accuracy = sd(Accuracy),
    SE_Accuracy = SD_Accuracy / sqrt(n()),
    .groups = "drop"
  )

print(cv_summary)

# Select optimal number of components
best_components <- cv_summary |>
  slice_max(
    Mean_Accuracy,
    n = 1,
    with_ties = FALSE
  )

print(best_components)

best_ncomp <- best_components$Components

# Accuracy across CV repetitions
repeat_results <- cv_results |>
  filter(Components == best_ncomp) |>
  group_by(Repeat) |>
  summarise(
    Accuracy = mean(Accuracy),
    .groups = "drop"
  )

print(repeat_results)

repeat_summary <- repeat_results |>
  summarise(
    Mean_Accuracy = mean(Accuracy),
    SD_Accuracy = sd(Accuracy),
    Min_Accuracy = min(Accuracy),
    Max_Accuracy = max(Accuracy)
  )

print(repeat_summary)


#Fit final model
gene_cols <- setdiff(names(train), "Class")

X_train <- as.matrix(train[, gene_cols])
X_test <- as.matrix(test[, gene_cols])

Y_train <- train$Class

# Remove zero-variance predictors
keep <- apply(X_train, 2, sd) > 0

X_train <- X_train[, keep, drop = FALSE]
X_test <- X_test[, keep, drop = FALSE]

# Standardize using full training data
center <- colMeans(X_train)
scale_values <- apply(X_train, 2, sd)

X_train_scaled <- scale(
  X_train,
  center = center,
  scale = scale_values
)

X_test_scaled <- scale(
  X_test,
  center = center,
  scale = scale_values
)

# Fit final PLS-DA model
final_plsda <- plsda(
  X_train_scaled,
  Y_train,
  ncomp = best_ncomp,
  scale = FALSE
)

# Extract training PLS scores
final_train_scores <- as.data.frame(
  final_plsda$variates$X
)

final_train_scores$Class <- Y_train

# Fit multinomial logistic regression
final_multinom <- multinom(
  Class ~ .,
  data = final_train_scores,
  trace = FALSE,
  maxit = 1000
)

# Independent test-set predictions

# Project test observations onto PLS components
final_test_scores <- predict(
  final_plsda,
  newdata = X_test_scaled
)$variates

final_test_scores <- as.data.frame(final_test_scores)

# Assign component names
names(final_test_scores) <- paste0(
  "comp", seq_len(ncol(final_test_scores))
)

# Keep selected components
final_test_scores <- final_test_scores[
  , paste0("comp", 1:best_ncomp),
  drop = FALSE
]

# Predict test classes
test_predicted <- predict(
  final_multinom,
  newdata = final_test_scores
)

# Actual and predicted test classes
plsda_predictions <- tibble(
  Class = test$Class,
  Predicted_Class = factor(
    test_predicted,
    levels = levels(train$Class)
  )
)

print(plsda_predictions)

# independent test set performance
test_accuracy <- accuracy(
  plsda_predictions,
  truth = Class,
  estimate = Predicted_Class
)

test_bal_accuracy <- bal_accuracy(
  plsda_predictions,
  truth = Class,
  estimate = Predicted_Class
)

test_f1 <- f_meas(
  plsda_predictions,
  truth = Class,
  estimate = Predicted_Class,
  estimator = "macro"
)

test_kappa <- kap(
  plsda_predictions,
  truth = Class,
  estimate = Predicted_Class
)

test_metrics <- bind_rows(
  test_accuracy,
  test_bal_accuracy,
  test_f1,
  test_kappa
)

print(test_metrics)


# confusion matrix
test_confusion <- conf_mat(
  plsda_predictions,
  truth = Class,
  estimate = Predicted_Class
)

print(test_confusion)

confusion_data <- as.data.frame(
  test_confusion$table
)


# Outputs
output_dir <- "PLSDA_Multinomial_Results"

dir.create(
  output_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

graph_dir <- file.path(output_dir, "Graphs")

dir.create(
  graph_dir,
  recursive = TRUE,
  showWarnings = FALSE
)

# save results
# CV accuracy for different components
write.csv(
  cv_summary,
  file.path(output_dir, "CV_Component_Accuracy.csv"),
  row.names = FALSE
)

# All fold-level CV results
write.csv(
  cv_results,
  file.path(output_dir, "All_CV_Results.csv"),
  row.names = FALSE
)

# Accuracy across repetitions
write.csv(
  repeat_results,
  file.path(output_dir, "Repeated_CV_Accuracy.csv"),
  row.names = FALSE
)

# Overall repeated CV summary
write.csv(
  repeat_summary,
  file.path(output_dir, "Repeated_CV_Summary.csv"),
  row.names = FALSE
)

# Selected number of components
write.csv(
  best_components,
  file.path(output_dir, "Selected_Components.csv"),
  row.names = FALSE
)

# Independent test performance
write.csv(
  test_metrics,
  file.path(output_dir, "Test_Performance.csv"),
  row.names = FALSE
)

# Test confusion matrix
write.csv(
  confusion_data,
  file.path(output_dir, "Test_Confusion_Matrix.csv"),
  row.names = FALSE
)

# Actual and predicted test classes
write.csv(
  plsda_predictions,
  file.path(output_dir, "Test_Predictions.csv"),
  row.names = FALSE
)

#Plots
# CV accuracy vs number of components

plot1 <- ggplot(
  cv_summary,
  aes(x = Components, y = Mean_Accuracy)
) +
  geom_line(color = "steelblue") +
  geom_point(color = "steelblue", size = 2.5) +
  geom_errorbar(
    aes(
      ymin = Mean_Accuracy - SE_Accuracy,
      ymax = Mean_Accuracy + SE_Accuracy
    ),
    width = 0.2
  ) +
  geom_vline(
    xintercept = best_ncomp,
    linetype = "dashed",
    color = "red"
  ) +
  labs(
    title = "PLS-DA + Multinomial Regression",
    subtitle = paste(
      "Optimal number of components:",
      best_ncomp
    ),
    x = "Number of PLS Components",
    y = "Mean CV Accuracy"
  ) +
  theme_minimal()

print(plot1)

# Plot 2: Accuracy across repetitions

plot2 <- ggplot(
  repeat_results,
  aes(x = Repeat, y = Accuracy)
) +
  geom_point(
    color = "steelblue",
    size = 3
  ) +
  geom_hline(
    yintercept = mean(repeat_results$Accuracy),
    linetype = "dashed",
    color = "red"
  ) +
  labs(
    title = "PLS-DA + Multinomial Regression",
    subtitle = "Classification Accuracy Across Repetitions",
    x = "CV Repetition",
    y = "Classification Accuracy"
  ) +
  theme_minimal()

print(plot2)

# Plot 3: Independent test confusion matrix

plot3 <- ggplot(
  confusion_data,
  aes(
    x = Truth,
    y = Prediction,
    fill = Freq
  )
) +
  geom_tile(
    color = "white",
    linewidth = 0.8
  ) +
  geom_text(
    aes(label = Freq),
    size = 5
  ) +
  scale_fill_gradient(
    low = "white",
    high = "steelblue"
  ) +
  scale_y_discrete(limits = rev) +
  labs(
    title = "PLS-DA + Multinomial Regression",
    subtitle = "Independent Test Confusion Matrix",
    x = "Actual Class",
    y = "Predicted Class",
    fill = "Frequency"
  ) +
  theme_minimal() +
  theme(
    plot.title = element_text(face = "bold"),
    panel.grid = element_blank()
  )

print(plot3)

# Save plots

ggsave(
  file.path(graph_dir, "CV_Component_Accuracy.png"),
  plot = plot1,
  width = 8,
  height = 5,
  dpi = 300
)

ggsave(
  file.path(graph_dir, "Repeated_CV_Accuracy.png"),
  plot = plot2,
  width = 8,
  height = 5,
  dpi = 300
)

ggsave(
  file.path(graph_dir, "Test_Confusion_Heatmap.png"),
  plot = plot3,
  width = 7,
  height = 6,
  dpi = 300
)


