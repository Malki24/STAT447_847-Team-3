# AI-assisted: ChatGPT (GPT-6) — verified by running the code,
# checking the repeated cross-validation results, examining gene
# selection frequencies and Jaccard similarity, and evaluating
# the final models using independent test-set accuracy and
# confusion matrices.

library(ISLR2)
library(glmnet)
library(ggplot2)

# set the seed and other values

set.seed(123)

seed <- 123
folds <- 5
repeats <- 10

enet_alpha <- 0.5

b_subsamples <- 40
subsample_frac <- 0.75
frequency_threshold <- 0.80

# load the data

data(Khan)

# prepare the training and test datasets

train <- as.data.frame(Khan$xtrain)
test <- as.data.frame(Khan$xtest)

names(train) <- paste0("gene_", seq_len(ncol(train)))
names(test) <- names(train)

train$class <- factor(Khan$ytrain)
test$class <- factor(Khan$ytest,
                     levels = levels(train$class))

x_train <- as.matrix(train[, -ncol(train)])
y_train <- train$class

x_test <- as.matrix(test[, -ncol(test)])
y_test <- test$class

# tune lambda using the training data

# create stratified folds for lambda tuning

set.seed(123)

fold_id <- integer(length(y_train))

for (i in levels(y_train)) {
  
  index <- which(y_train == i)
  
  fold_id[index] <- sample(
    rep(1:folds, length.out = length(index))
  )
}

# fit elastic net using cross-validation

set.seed(123)

enet_cv <- cv.glmnet(
  x = x_train,
  y = y_train,
  family = "multinomial",
  alpha = enet_alpha,
  type.measure = "class",
  foldid = fold_id
)

best_lambda <- enet_cv$lambda.min

best_lambda

# create stratified folds

create_folds <- function(y, k = 5) {
  
  fold_id <- integer(length(y))
  
  for (i in levels(y)) {
    
    index <- which(y == i)
    
    fold_id[index] <- sample(
      rep(1:k, length.out = length(index))
    )
  }
  
  return(fold_id)
}


# fit elastic net

fit_enet <- function(x, y, lambda) {
  
  fit <- glmnet(
    x = x,
    y = y,
    family = "multinomial",
    alpha = enet_alpha,
    lambda = lambda
  )
  
  return(fit)
}


# predict the class labels

predict_enet <- function(fit, x, lambda) {
  
  predictions <- predict(
    fit,
    newx = x,
    type = "class",
    s = lambda
  )
  
  return(factor(as.vector(predictions),
                levels = levels(y_train)))
}


# identify the selected genes

selected_genes <- function(fit, lambda) {
  
  coefficients <- coef(fit, s = lambda)
  
  selected <- character(0)
  
  for (i in seq_along(coefficients)) {
    
    coefficient_matrix <- as.matrix(coefficients[[i]])
    
    genes <- rownames(coefficient_matrix)[
      abs(coefficient_matrix[, 1]) > 1e-10
    ]
    
    genes <- setdiff(genes, "(Intercept)")
    
    selected <- union(selected, genes)
  }
  
  return(selected)
}


# calculate the jaccard similarity

jaccard_similarity <- function(selection_list) {
  
  if (length(selection_list) < 2) {
    return(NA_real_)
  }
  
  similarities <- c()
  
  for (i in 1:(length(selection_list) - 1)) {
    
    for (j in (i + 1):length(selection_list)) {
      
      genes_1 <- selection_list[[i]]
      genes_2 <- selection_list[[j]]
      
      union_genes <- union(genes_1, genes_2)
      common_genes <- intersect(genes_1, genes_2)
      
      if (length(union_genes) > 0) {
        
        similarities <- c(
          similarities,
          length(common_genes) / length(union_genes)
        )
      }
    }
  }
  
  if (length(similarities) == 0) {
    return(NA_real_)
  }
  
  return(mean(similarities))
}


#stability selection function

run_stability <- function(x, y,
                          b = 40,
                          fraction = 0.75,
                          lambda,
                          threshold = 0.80) {
  
  gene_names <- colnames(x)
  
  selection_list <- vector("list", b)
  
  selection_count <- setNames(
    rep(0, ncol(x)),
    gene_names
  )
  
  for (i in 1:b) {
    
    # select a random subsample from each class
    
    set.seed(seed + i)
    
    sample_index <- unlist(
      lapply(levels(y), function(class_name) {
        
        class_index <- which(y == class_name)
        
        sample_size <- max(
          1,
          floor(length(class_index) * fraction)
        )
        
        sample(class_index, sample_size)
      })
    )
    
    x_sub <- x[sample_index, , drop = FALSE]
    y_sub <- droplevels(y[sample_index])
    
    # fit elastic net using the subsample
    
    fit <- fit_enet(
      x = x_sub,
      y = y_sub,
      lambda = lambda
    )
    
    # identify the selected genes
    
    selected <- selected_genes(
      fit = fit,
      lambda = lambda
    )
    
    selection_list[[i]] <- selected
    
    selection_count[selected] <- selection_count[selected] + 1
  }
  
  # calculate selection frequencies
  
  selection_frequency <- selection_count / b
  
  # select genes with frequency greater than or equal to the threshold
  
  stable_genes <- names(selection_frequency)[
    selection_frequency >= threshold
  ]
  
  # calculate the jaccard similarity
  
  mean_jaccard <- jaccard_similarity(selection_list)
  
  return(list(
    stable_genes = stable_genes,
    frequency = selection_frequency,
    selections = selection_list,
    jaccard = mean_jaccard
  ))
}


# repeated 5-fold cross-validation

# store the results

cv_results <- data.frame(
  repeat_no = integer(),
  fold = integer(),
  enet_accuracy = numeric(),
  stability_accuracy = numeric(),
  number_of_genes = integer(),
  jaccard = numeric()
)

# perform repeated cross-validation

for (r in 1:repeats) {
  
  cat("\nrepeat:", r, "\n")
  
  set.seed(seed + r)
  
  fold_id <- create_folds(
    y = y_train,
    k = folds
  )
  
  for (f in 1:folds) {
    
    cat("fold:", f, "\n")
    
    # divide the data into training and validation sets
    
    train_index <- which(fold_id != f)
    validation_index <- which(fold_id == f)
    
    x_fold_train <- x_train[train_index, , drop = FALSE]
    y_fold_train <- y_train[train_index]
    
    x_validation <- x_train[validation_index, , drop = FALSE]
    y_validation <- y_train[validation_index]
    
    # model 1: elastic net using all genes
    
    enet_fit <- fit_enet(
      x = x_fold_train,
      y = y_fold_train,
      lambda = best_lambda
    )
    
    enet_predictions <- predict_enet(
      fit = enet_fit,
      x = x_validation,
      lambda = best_lambda
    )
    
    enet_accuracy <- mean(
      enet_predictions == y_validation
    )
    
    # model 2: stability selection followed by elastic net
    
    stability_result <- run_stability(
      x = x_fold_train,
      y = y_fold_train,
      b = b_subsamples,
      fraction = subsample_frac,
      lambda = best_lambda,
      threshold = frequency_threshold
    )
    
    stable_genes <- stability_result$stable_genes
    
    # use the most frequently selected gene if no gene meets the threshold
    
    if (length(stable_genes) == 0) {
      
      stable_genes <- names(stability_result$frequency)[
        which.max(stability_result$frequency)
      ]
      
    }
    
    # fit elastic net using the selected genes
    
    stability_fit <- fit_enet(
      x = x_fold_train[, stable_genes, drop = FALSE],
      y = y_fold_train,
      lambda = best_lambda
    )
    
    stability_predictions <- predict_enet(
      fit = stability_fit,
      x = x_validation[, stable_genes, drop = FALSE],
      lambda = best_lambda
    )
    
    stability_accuracy <- mean(
      stability_predictions == y_validation
    )
    
    # save the results
    cv_results <- rbind(
      cv_results,
      data.frame(
        repeat_no = r,
        fold = f,
        enet_accuracy = enet_accuracy,
        stability_accuracy = stability_accuracy,
        number_of_genes = length(stable_genes),
        jaccard = stability_result$jaccard
      )
    )
  }
}


# summarize the repeated cross-validation results

# calculate the mean accuracy within each repetition

repeat_results <- aggregate(
  cbind(enet_accuracy, stability_accuracy) ~ repeat_no,
  data = cv_results,
  FUN = mean
)

# calculate the difference in accuracy

repeat_results$accuracy_difference <-
  repeat_results$stability_accuracy -
  repeat_results$enet_accuracy

# summarize the results across repetitions

cv_summary <- data.frame(
  model = c("elastic net", "stability selection + elastic net"),
  
  mean_accuracy = c(
    mean(repeat_results$enet_accuracy),
    mean(repeat_results$stability_accuracy)
  ),
  
  sd_accuracy = c(
    sd(repeat_results$enet_accuracy),
    sd(repeat_results$stability_accuracy)
  )
)

cv_summary

# average number of selected genes

mean(cv_results$number_of_genes)

# average jaccard similarity

mean(cv_results$jaccard, na.rm = TRUE)

# average difference in accuracy

mean(repeat_results$accuracy_difference)


# final stability selection using the complete training data

set.seed(123)

final_stability <- run_stability(
  x = x_train,
  y = y_train,
  b = b_subsamples,
  fraction = subsample_frac,
  lambda = best_lambda,
  threshold = frequency_threshold
)

final_stable_genes <- final_stability$stable_genes

# use the most frequently selected gene if no gene meets the threshold

if (length(final_stable_genes) == 0) {
  
  final_stable_genes <- names(final_stability$frequency)[
    which.max(final_stability$frequency)
  ]
  
}

length(final_stable_genes)


#fit the final models and evaluate them using the test data

# model 1: elastic net using all genes

final_enet_fit <- fit_enet(
  x = x_train,
  y = y_train,
  lambda = best_lambda
)

final_enet_predictions <- predict_enet(
  fit = final_enet_fit,
  x = x_test,
  lambda = best_lambda
)

# model 2: stability selection followed by elastic net

final_stability_fit <- fit_enet(
  x = x_train[, final_stable_genes, drop = FALSE],
  y = y_train,
  lambda = best_lambda
)

final_stability_predictions <- predict_enet(
  fit = final_stability_fit,
  x = x_test[, final_stable_genes, drop = FALSE],
  lambda = best_lambda
)

# calculate test accuracy

test_accuracy <- data.frame(
  model = c("elastic net", "stability selection + elastic net"),
  
  test_accuracy = c(
    mean(final_enet_predictions == y_test),
    mean(final_stability_predictions == y_test)
  )
)

test_accuracy


#confusion matrices

# elastic net

enet_confusion <- table(
  actual = y_test,
  predicted = final_enet_predictions
)

enet_confusion

# stability selection + elastic net

stability_confusion <- table(
  actual = y_test,
  predicted = final_stability_predictions
)

stability_confusion


# confusion matrix heatmap function

plot_confusion_heatmap <- function(confusion_matrix, model_name) {
  cm_data <- as.data.frame(confusion_matrix)
  
  ggplot(
    cm_data,
    aes(x = predicted, y = actual, fill = Freq)
  ) +
    geom_tile(colour = "white", linewidth = 1) +
    geom_text(
      aes(label = Freq),
      size = 5,
      fontface = "bold"
    ) +
    scale_fill_gradient(
      low = "white",
      high = "steelblue"
    ) +
    labs(
      title = paste("Confusion Matrix:", model_name),
      x = "Predicted Class",
      y = "Actual Class",
      fill = "Count"
    ) +
    theme_minimal() +
    theme(
      plot.title = element_text(
        hjust = 0.5,
        face = "bold",
        size = 14
      ),
      axis.text = element_text(size = 11),
      axis.title = element_text(size = 12),
      panel.grid = element_blank()
    ) +
    coord_fixed()
}


# create confusion matrix heatmaps

cm_plot_enet <- plot_confusion_heatmap(
  enet_confusion,
  "Elastic Net"
)

cm_plot_stability <- plot_confusion_heatmap(
  stability_confusion,
  "Stability Selection + Elastic Net"
)

print(cm_plot_enet)
print(cm_plot_stability)


#gene selection frequency

frequency_table <- data.frame(
  gene = names(final_stability$frequency),
  frequency = as.numeric(final_stability$frequency)
)

frequency_table <- frequency_table[
  order(frequency_table$frequency, decreasing = TRUE),
]

head(frequency_table, 30)

# threshold sensitivity analysis

thresholds <- c(0.60, 0.70, 0.80, 0.90)

threshold_results <- data.frame()

for (threshold in thresholds) {
  
  # select genes based on the current threshold
  
  selected_genes_threshold <- names(final_stability$frequency)[
    final_stability$frequency >= threshold
  ]
  
  # use the two most frequently selected genes if fewer than two are selected
  
  if (length(selected_genes_threshold) < 2) {
    
    selected_genes_threshold <- names(
      sort(final_stability$frequency, decreasing = TRUE)
    )[1:2]
    
  }
  
  # fit elastic net using the selected genes
  
  threshold_fit <- fit_enet(
    x = x_train[, selected_genes_threshold, drop = FALSE],
    y = y_train,
    lambda = best_lambda
  )
  
  threshold_predictions <- predict_enet(
    fit = threshold_fit,
    x = x_test[, selected_genes_threshold, drop = FALSE],
    lambda = best_lambda
  )
  
  threshold_accuracy <- mean(
    threshold_predictions == y_test
  )
  
  # save the results
  
  threshold_results <- rbind(
    threshold_results,
    data.frame(
      threshold = threshold,
      number_of_genes = length(selected_genes_threshold),
      test_accuracy = threshold_accuracy
    )
  )
}

threshold_results


# plots

# plot 1: compare repeated cross-validation accuracy

accuracy_plot_data <- data.frame(
  repeat_no = rep(1:repeats, 2),
  
  accuracy = c(
    repeat_results$enet_accuracy,
    repeat_results$stability_accuracy
  ),
  
  model = rep(
    c("elastic net", "stability selection + elastic net"),
    each = repeats
  )
)

p1 <- ggplot(
  accuracy_plot_data,
  aes(x = repeat_no, y = accuracy, colour = model)
) +
  geom_line() +
  geom_point() +
  labs(
    title = "repeated cross-validation accuracy",
    x = "repeat",
    y = "accuracy",
    colour = "model"
  ) +
  theme_minimal()

print(p1)


# plot 2: compare the accuracy differences

p2 <- ggplot(
  repeat_results,
  aes(x = repeat_no, y = accuracy_difference)
) +
  geom_hline(yintercept = 0, linetype = "dashed") +
  geom_line() +
  geom_point() +
  labs(
    title = "accuracy difference across repetitions",
    x = "repeat",
    y = "stability selection accuracy - elastic net accuracy"
  ) +
  theme_minimal()

print(p2)


# plot 3: selection frequency of the top 30 genes

top_genes <- head(frequency_table, 30)

p3 <- ggplot(
  top_genes,
  aes(
    x = reorder(gene, frequency),
    y = frequency
  )
) +
  geom_col() +
  coord_flip() +
  geom_hline(
    yintercept = frequency_threshold,
    linetype = "dashed"
  ) +
  labs(
    title = "selection frequency of the top 30 genes",
    x = "gene",
    y = "selection frequency"
  ) +
  theme_minimal()

print(p3)


# plot 4: distribution of selection frequencies

p4 <- ggplot(
  frequency_table,
  aes(x = frequency)
) +
  geom_histogram(
    bins = 20,
    colour = "black"
  ) +
  geom_vline(
    xintercept = frequency_threshold,
    linetype = "dashed"
  ) +
  labs(
    title = "distribution of gene selection frequencies",
    x = "selection frequency",
    y = "number of genes"
  ) +
  theme_minimal()

print(p4)


# plot 5: threshold sensitivity

p5 <- ggplot(
  threshold_results,
  aes(x = threshold, y = test_accuracy)
) +
  geom_line() +
  geom_point() +
  labs(
    title = "test accuracy for different selection thresholds",
    x = "selection frequency threshold",
    y = "test accuracy"
  ) +
  theme_minimal()

print(p5)


# save the results
# Outputs
output_dir <- "Stability_selection_Results"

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

# save the cross-validation results

write.csv(
  cv_results,
  "stability_cv_fold_results.csv",
  row.names = FALSE
)

write.csv(
  repeat_results,
  "stability_cv_repeat_results.csv",
  row.names = FALSE
)

write.csv(
  cv_summary,
  "stability_cv_summary.csv",
  row.names = FALSE
)

# save the test results

write.csv(
  test_accuracy,
  "stability_test_accuracy.csv",
  row.names = FALSE
)

write.csv(
  enet_confusion,
  "elastic_net_confusion_matrix.csv"
)

write.csv(
  stability_confusion,
  "stability_confusion_matrix.csv"
)

# save the gene selection results

write.csv(
  frequency_table,
  "gene_selection_frequencies.csv",
  row.names = FALSE
)

write.csv(
  threshold_results,
  "threshold_sensitivity_results.csv",
  row.names = FALSE
)

# save the plots

ggsave(
  "repeated_cv_accuracy.png",
  p1,
  width = 8,
  height = 5
)

ggsave(
  "accuracy_difference.png",
  p2,
  width = 8,
  height = 5
)

ggsave(
  "top_30_gene_frequencies.png",
  p3,
  width = 8,
  height = 6
)

ggsave(
  "gene_frequency_distribution.png",
  p4,
  width = 8,
  height = 5
)

ggsave(
  "threshold_sensitivity.png",
  p5,
  width = 8,
  height = 5
)


# save confusion matrix heatmaps as high-resolution PNG files

ggsave(
  "elastic_net_confusion_heatmap.png",
  cm_plot_enet,
  width = 7,
  height = 6,
  dpi = 300
)

ggsave(
  "stability_confusion_heatmap.png",
  cm_plot_stability,
  width = 7,
  height = 6,
  dpi = 300
)


