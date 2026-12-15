# AI-assisted: ChatGPT (GPT-6) — verified by running the code,
# checking the repeated stratified cross-validation results,
# examining the accuracy across different lambda values,
# confirming the selected penalization method and tuning parameter,
# and evaluating the final model using independent test-set
# accuracy and the confusion matrix.

library(glmnet)
library(ISLR2)
library(rsample)
library(dplyr)
library(ggplot2)

data(Khan)

x_train <- as.matrix(Khan$xtrain)
y_train <- factor(Khan$ytrain)

reps <- 10
folds <- 5

alphas <- c(Ridge = 0, Lasso = 1, ElasticNet = 0.5)

set.seed(123)

# Common lambda grid for all three methods
lambda_grid <- 10^seq(4, -4, length.out = 100)

# Repeated 5-fold CV
penalization_repcv_results <- data.frame()

for (i in 1:reps){# Generate fold assignments
  #foldid <- sample(rep(1:folds, length.out = nrow(x_train)))
  
  # Generate stratified folds
  fold_data_id <- data.frame(
    ID = seq_len(nrow(x_train)),
    Class = y_train
  )
  
  folds_data <- vfold_cv(
    fold_data_id,
    v = folds,
    strata = Class
  )
  
  for(f in 1:folds){
  
    split <- folds_data$splits[[f]]
    
    train <- analysis(split)$ID
    valid <- assessment(split)$ID
    
    x_tr <- x_train[train, , drop = FALSE]
    y_tr <- y_train[train]
    
    x_val <- x_train[valid, , drop = FALSE]
    y_val <- y_train[valid]
    
    # Fit each penalization method
    for (method in names(alphas)) {
      fit <- glmnet(
        x_tr,
        y_tr,
        family = "multinomial",
        lambda = lambda_grid,
        alpha = unname(alphas[method])
      )
      
      for (lam in lambda_grid) {
        # predict validation observations
        pred <- predict(
          fit,
          newx = x_val,
          s = lam,
          type = "class"
        )
        
        # validation accuracy
        correct_pred <- sum(as.character(pred) == as.character(y_val))
        
        penalization_repcv_results <- rbind(
          penalization_repcv_results,
          data.frame(
            Method = method,
            Repetition = i,
            Fold = f,
            lambda = lam,
            Correct = correct_pred,
            Total = length(y_val),
            Accuracy = correct_pred/length(y_val)
          )
        )
      }
    }
  }
}

# Mean accuracy and SD across repetitions for reach method
result_summary <- penalization_repcv_results |>
group_by(Method) |>
  summarise(
    Mean_Accuracy = mean(Accuracy),
    SD_Accuracy = sd(Accuracy),
    .groups = "drop"
  )

print(result_summary)

# Mean accuracy and SD across repetitions
repeat_summary_lambda <- penalization_repcv_results |>
  group_by(Method, Repetition, lambda) |>
  summarise(
    Accuracy = sum(Correct) / sum(Total),
    .groups = "drop"
  )

result_summary_lambda <- repeat_summary_lambda |>
  group_by(Method,lambda) |>
  summarise(
    Mean_Accuracy = mean(Accuracy),
    #SD_Accuracy = sd(Accuracy),
    .groups = "drop"
  )

print(result_summary_lambda)

# SELECT THE BEST LAMBDA FOR EACH METHOD

best_lambda_by_method <- result_summary_lambda |>
  group_by(Method) |>
  slice_max(
    order_by = Mean_Accuracy,
    n = 1,
    with_ties = FALSE
  ) |>
  ungroup()

print(best_lambda_by_method)

selected_lambda_results <- repeat_summary_lambda |>
  inner_join(
    best_lambda_by_method |> select(Method, lambda),
    by = c("Method", "lambda")
  )

# Compare methods using their selected lambda values

selected_method_summary <- selected_lambda_results |>
  group_by(Method) |>
  summarise(
    Mean_CV_Accuracy = mean(Accuracy),
    SD_CV_Accuracy = sd(Accuracy),
    .groups = "drop"
  )

print(selected_method_summary)


# Select best alpha(method) and lambda

# Best method based on mean CV accuracy at selected lambda
best_method <- selected_method_summary$Method[
  which.max(selected_method_summary$Mean_CV_Accuracy)
]

best_alpha <- unname(alphas[best_method])

# Best lambda
best_lambda <- best_lambda_by_method |>
  filter(Method == best_method) |>
  pull(lambda)

cat("Best method:", best_method, "\n")
cat("Best alpha:", best_alpha, "\n")
cat("Best lambda:", best_lambda, "\n")

# Final model

# Fit the selected model using all 63 training observations
final_model <- glmnet(
  x_train,
  y_train,
  family = "multinomial",
  alpha = best_alpha,
  lambda = best_lambda
)

print(final_model)

# Independent test evaluation

x_test <- as.matrix(Khan$xtest)

y_test <- factor(
  Khan$ytest,
  levels = levels(y_train)
)

# Predict test classes
test_pred <- as.character(
  predict(
    final_model,
    newx = x_test,
    s = best_lambda,
    type = "class"
  )
)

# Test accuracy
test_accuracy <- mean(
  test_pred == as.character(y_test)
)

print(test_accuracy)

# Confusion matrix
test_confusion <- table(
  Actual = y_test,
  Predicted = test_pred
)

print(test_confusion)

# Convert confusion matrix to a data frame
confusion_data <- as.data.frame(test_confusion)

# Display repeated CV results

# Accuracy per method
p1 <- ggplot(penalization_repcv_results,
             aes(x = Method, y = Accuracy, fill = Method)) +
  geom_violin(trim = FALSE) +
  geom_boxplot(width = 0.15, fill = "white") +
  labs(
    title = "Distribution of Repeated CV Accuracy",
    x = "Penalization Method",
    y = "Classification Accuracy"
  ) +
  theme_minimal()

p2 <- ggplot(selected_lambda_results,
             aes(x = Method, y = Accuracy, fill = Method)) +
  geom_violin(trim = FALSE) +
  geom_boxplot(width = 0.15, fill = "white") +
  labs(
    title = "Repeated CV Accuracy at Selected Lambda",
    x = "Penalization Method",
    y = "Classification Accuracy"
  ) +
  theme_minimal()

# Lambda tuning
p3 <- ggplot(
  result_summary_lambda,
  aes(x = lambda, y = Mean_Accuracy, color = Method)
) +
  geom_line(linewidth = 0.8) +
  geom_point(size = 1) +
  scale_x_log10() +
  labs(
    title = "Repeated CV Accuracy Across Lambda Values",
    x = "Lambda (log scale)",
    y = "Mean CV Accuracy",
    color = "Method"
  ) +
  theme_minimal()

# Confusion matrix heatmap
p4 <- ggplot(confusion_data,
             aes(x = Predicted, y = Actual, fill = Freq)) +
  geom_tile(color = "white", linewidth = 1) +
  geom_text(aes(label = Freq), size = 6) +
  scale_fill_gradient(
    low = "white",
    high = "steelblue"
  ) +
  labs(
    title = "Confusion Matrix - Independent Test Data",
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

print(p4)

########################################################################
#Save outputs and plots

# Create a main output folder
output_dir <- "Penalization_Results"

dir.create(output_dir, showWarnings = FALSE)

# Create subfolders
table_dir <- file.path(output_dir, "Tables")
plot_dir <- file.path(output_dir, "Plots")

dir.create(table_dir, showWarnings = FALSE)
dir.create(plot_dir, showWarnings = FALSE)

# Repeated CV results (all folds, repetitions and lambda values)
write.csv(
  penalization_repcv_results,
  file.path(table_dir, "Repeated_CV_Results.csv"),
  row.names = FALSE
)

# Overall accuracy summary for each method
write.csv(
  result_summary,
  file.path(table_dir, "Method_Accuracy_Summary.csv"),
  row.names = FALSE
)

# Mean accuracy for each method and lambda
write.csv(
  result_summary_lambda,
  file.path(table_dir, "Lambda_Accuracy_Summary.csv"),
  row.names = FALSE
)

# Best lambda for each method
write.csv(
  best_lambda_by_method,
  file.path(table_dir, "Best_Lambda_By_Method.csv"),
  row.names = FALSE
)

# Selected model
write.csv(
  selected_method_summary,
  file.path(table_dir, "Selected_Method_CV_Summary.csv"),
  row.names = FALSE
)

# Independent test confusion matrix
write.csv(
  as.data.frame.matrix(test_confusion),
  file.path(table_dir, "Test_Confusion_Matrix.csv")
)

# Independent test accuracy
write.csv(
  data.frame(Test_Accuracy = test_accuracy),
  file.path(table_dir, "Test_Accuracy.csv"),
  row.names = FALSE
)

# Selected best model information
best_model_info <- data.frame(
  Best_Method = best_method,
  Best_Alpha = best_alpha,
  Best_Lambda = best_lambda
)

write.csv(
  best_model_info,
  file.path(table_dir, "Best_Model_Information.csv"),
  row.names = FALSE
)

#Violin plot 1
ggsave(
  filename = file.path(plot_dir, "Repeated_CV_Accuracy.png"),
  plot = p1,
  width = 8,
  height = 6,
  dpi = 300
)

#violin plot 2
ggsave(
  filename = file.path(plot_dir, "Selected_Lambda_Accuracy.png"),
  plot = p2,
  width = 8,
  height = 6,
  dpi = 300
)

# Lambda tuning plot
ggsave(
  filename = file.path(plot_dir, "Lambda_Tuning_Curve.png"),
  plot = p3,
  width = 9,
  height = 6,
  dpi = 300
)

# Save indeendent test confusion matrix plot
ggsave(
  filename = file.path(plot_dir, "Test_Confusion_Matrix.png"),
  plot = p4,
  width = 7,
  height = 6,
  dpi = 300
)
