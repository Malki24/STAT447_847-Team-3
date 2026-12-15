# AI-assisted: ChatGPT (GPT-6) — verified by running the code,
# checking the repeated stratified cross-validation results,
# comparing screening inside and outside cross-validation,
# examining the permuted-response results to assess selection bias,
# and evaluating the final ridge classifier using independent
# test-set accuracy and the confusion matrix.

library(ISLR2)
library(glmnet)
library(rsample)
library(dplyr)
library(ggplot2)

data(Khan)

# prepare data and create results folder

x_train <- as.matrix(Khan$xtrain)
y_train <- factor(Khan$ytrain)

fixed_k <- 20
lambda <- 0.1
repeats <- 10

output_folder <- "marginal_screening_results"

if (!dir.exists(output_folder)) {
  dir.create(output_folder)
}

# rank genes using anova f-statistics

rank_genes <- function(x, y) {
  
  y <- droplevels(factor(y))
  
  overall <- colMeans(x)
  total <- colSums(sweep(x, 2, overall)^2)
  between <- numeric(ncol(x))
  
  for (cl in levels(y)) {
    
    group <- x[y == cl, , drop = FALSE]
    
    between <- between +
      nrow(group) * (colMeans(group) - overall)^2
  }
  
  within <- pmax(total - between, 1e-10)
  
  f_stat <- (between / (nlevels(y) - 1)) /
    (within / (nrow(x) - nlevels(y)))
  
  f_stat[total < 1e-10 | !is.finite(f_stat)] <- -Inf
  
  order(f_stat, decreasing = TRUE)
}

# fit ridge classifier and predict

predict_with_genes <- function(x_tr, y_tr, x_val, genes) {
  
  fit <- glmnet(
    x_tr[, genes, drop = FALSE],
    y_tr,
    family = "multinomial",
    alpha = 0,
    lambda = lambda
  )
  
  as.character(predict(
    fit,
    x_val[, genes, drop = FALSE],
    s = lambda,
    type = "class"
  ))
}

# repeated stratified 5-fold cv

set.seed(123)

folds <- vfold_cv(
  data.frame(
    row = seq_len(nrow(x_train)),
    class = y_train
  ),
  v = 5,
  repeats = repeats,
  strata = class
)

global_rank <- rank_genes(x_train, y_train)

screen_results <- data.frame()


# evaluate original responses

for (i in seq_len(nrow(folds))) {
  
  tr <- analysis(folds$splits[[i]])$row
  va <- assessment(folds$splits[[i]])$row
  
  x_tr <- x_train[tr, , drop = FALSE]
  y_tr <- y_train[tr]
  
  x_val <- x_train[va, , drop = FALSE]
  y_val <- y_train[va]
  
  # a. screening inside cv
  
  genes_inside <- rank_genes(x_tr, y_tr)[1:fixed_k]
  
  pred_inside <- predict_with_genes(
    x_tr, y_tr, x_val, genes_inside
  )
  
  screen_results <- rbind(
    screen_results,
    data.frame(
      method = "screen_inside",
      repetition = folds$id[i],
      correct = sum(pred_inside == as.character(y_val)),
      total = length(y_val)
    )
  )
  
  # b. screening outside cv
  
  genes_outside <- global_rank[1:fixed_k]
  
  pred_outside <- predict_with_genes(
    x_tr, y_tr, x_val, genes_outside
  )
  
  screen_results <- rbind(
    screen_results,
    data.frame(
      method = "screen_outside",
      repetition = folds$id[i],
      correct = sum(pred_outside == as.character(y_val)),
      total = length(y_val)
    )
  )
}

# permutation analysis

set.seed(123)

y_perm <- factor(
  sample(as.character(y_train)),
  levels = levels(y_train)
)

set.seed(123)

perm_folds <- vfold_cv(
  data.frame(
    row = seq_len(nrow(x_train)),
    class = y_perm
  ),
  v = 5,
  repeats = repeats,
  strata = class
)

perm_global_rank <- rank_genes(x_train, y_perm)

for (i in seq_len(nrow(perm_folds))) {
  
  tr <- analysis(perm_folds$splits[[i]])$row
  va <- assessment(perm_folds$splits[[i]])$row
  
  x_tr <- x_train[tr, , drop = FALSE]
  y_tr <- y_perm[tr]
  
  x_val <- x_train[va, , drop = FALSE]
  y_val <- y_perm[va]
  
  # a. permuted screening inside cv
  
  genes_inside <- rank_genes(x_tr, y_tr)[1:fixed_k]
  
  pred_inside <- predict_with_genes(
    x_tr, y_tr, x_val, genes_inside
  )
  
  screen_results <- rbind(
    screen_results,
    data.frame(
      method = "permuted_inside",
      repetition = perm_folds$id[i],
      correct = sum(pred_inside == as.character(y_val)),
      total = length(y_val)
    )
  )
  
  # b. permuted screening outside cv
  
  genes_outside <- perm_global_rank[1:fixed_k]
  
  pred_outside <- predict_with_genes(
    x_tr, y_tr, x_val, genes_outside
  )
  
  screen_results <- rbind(
    screen_results,
    data.frame(
      method = "permuted_outside",
      repetition = perm_folds$id[i],
      correct = sum(pred_outside == as.character(y_val)),
      total = length(y_val)
    )
  )
}


# save fold-level results

write.csv(
  screen_results,
  file.path(output_folder, "screening_fold_results.csv"),
  row.names = FALSE
)

# calculate accuracy per method per repetition

screen_by_repeat <- screen_results |>
  group_by(method, repetition) |>
  summarise(
    accuracy = sum(correct) / sum(total),
    .groups = "drop"
  )

write.csv(
  screen_by_repeat,
  file.path(output_folder, "screening_by_repeat.csv"),
  row.names = FALSE
)

# summary statistics

screen_summary <- screen_by_repeat |>
  group_by(method) |>
  summarise(
    mean_accuracy = mean(accuracy),
    sd_accuracy = sd(accuracy),
    .groups = "drop"
  )

print(screen_summary)

write.csv(
  screen_summary,
  file.path(output_folder, "screening_summary.csv"),
  row.names = FALSE
)

# permuted-label majority-class baseline

permuted_baseline <- max(prop.table(table(y_perm)))

print(permuted_baseline)

baseline_results <- data.frame(
  majority_class_baseline = permuted_baseline
)

write.csv(
  baseline_results,
  file.path(output_folder, "permuted_baseline.csv"),
  row.names = FALSE
)

# plot repeated cv accuracy

screen_plot <- ggplot(
  screen_by_repeat,
  aes(x = method, y = accuracy, fill = method)
) +
  geom_boxplot(alpha = 0.75, width = 0.65) +
  geom_jitter(
    width = 0.12,
    size = 2,
    alpha = 0.7
  ) +
  labs(
    title = "marginal screening and selection bias",
    x = "method",
    y = "repeated cv accuracy"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    legend.position = "none",
    axis.text.x = element_text(
      angle = 25,
      hjust = 1
    ),
    plot.title = element_text(
      hjust = 0.5,
      face = "bold"
    )
  )

print(screen_plot)

ggsave(
  filename = file.path(
    output_folder,
    "screening_accuracy_boxplot.png"
  ),
  plot = screen_plot,
  width = 9,
  height = 6,
  dpi = 300
)

# final model using all training observations

final_rank <- rank_genes(x_train, y_train)

final_genes <- final_rank[1:fixed_k]

print(final_genes)

# save selected genes and their rankings

gene_names <- colnames(x_train)

if (is.null(gene_names)) {
  gene_names <- paste0("gene_", seq_len(ncol(x_train)))
}

selected_genes <- data.frame(
  rank = seq_len(fixed_k),
  gene_index = final_genes,
  gene_name = gene_names[final_genes]
)

print(selected_genes)

write.csv(
  selected_genes,
  file.path(output_folder, "selected_genes.csv"),
  row.names = FALSE
)

# fit final ridge classifier

final_screen_model <- glmnet(
  x_train[, final_genes, drop = FALSE],
  y_train,
  family = "multinomial",
  alpha = 0,
  lambda = lambda
)

print(final_screen_model)

# evaluate using independent test set

x_test <- as.matrix(Khan$xtest)

y_test <- factor(
  Khan$ytest,
  levels = levels(y_train)
)

test_pred <- as.character(predict(
  final_screen_model,
  newx = x_test[, final_genes, drop = FALSE],
  s = lambda,
  type = "class"
))

# test accuracy

test_accuracy <- mean(
  test_pred == as.character(y_test)
)

print(test_accuracy)

test_accuracy_results <- data.frame(
  test_accuracy = test_accuracy
)

write.csv(
  test_accuracy_results,
  file.path(output_folder, "test_accuracy.csv"),
  row.names = FALSE
)

# save actual and predicted classes

test_predictions <- data.frame(
  observation = seq_along(y_test),
  actual = as.character(y_test),
  predicted = test_pred,
  correct = as.character(y_test) == test_pred
)

write.csv(
  test_predictions,
  file.path(output_folder, "test_predictions.csv"),
  row.names = FALSE
)

# confusion matrix

confusion_matrix <- table(
  actual = y_test,
  predicted = factor(
    test_pred,
    levels = levels(y_train)
  )
)

print(confusion_matrix)

write.csv(
  as.data.frame.matrix(confusion_matrix),
  file.path(output_folder, "test_confusion_matrix.csv")
)

# confusion matrix heatmap

confusion_df <- as.data.frame(confusion_matrix)

confusion_plot <- ggplot(
  confusion_df,
  aes(
    x = predicted,
    y = actual,
    fill = Freq
  )
) +
  geom_tile(color = "white", linewidth = 0.8) +
  geom_text(
    aes(label = Freq),
    size = 5
  ) +
  scale_fill_gradient(
    low = "white",
    high = "steelblue"
  ) +
  labs(
    title = "confusion matrix - independent test set",
    x = "predicted class",
    y = "actual class",
    fill = "count"
  ) +
  theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(
      hjust = 0.5,
      face = "bold"
    ),
    panel.grid = element_blank()
  )

print(confusion_plot)

ggsave(
  filename = file.path(
    output_folder,
    "test_confusion_matrix_heatmap.png"
  ),
  plot = confusion_plot,
  width = 7,
  height = 6,
  dpi = 300
)

