# ORIGINAL Breiman & Cutler Random Forest - R randomForest (CRAN)
library(randomForest)    # Breiman & Cutler's original Fortran, R port by Liaw & Wiener

d <- read.csv("outputs/partition.csv")
desc <- c("MolWt", "NumHDonors", "NumHAcceptors", "TPSA", "MolLogP", "NumRotatableBonds", "HeavyAtomCount", "RingCount")
d$y <- factor(d$FRUITY, levels = c(0, 1))
dev  <- d[d$partition == "dev", ]
test <- d[d$partition == "test", ]

fit_rf <- function(train) {
  n <- table(train$y)
  set.seed(42)
  randomForest(x = train[, desc], y = train$y, ntree = 500, mtry = 2,
               replace = TRUE, nodesize = 1, classwt = as.numeric(sum(n) / (2 * n)))
}

dev$score <- NA
for (k in 0:4) {
  m <- fit_rf(dev[dev$inner_fold != k, ])
  idx <- dev$inner_fold == k
  dev$score[idx] <- predict(m, dev[idx, desc], type = "prob")[, "1"]
}
m <- fit_rf(dev)
test$score <- predict(m, test[, desc], type = "prob")[, "1"]

out <- rbind(data.frame(canon = dev$canon, group = dev$group, FRUITY = dev$FRUITY, score = dev$score, set = "dev_oof"),
             data.frame(canon = test$canon, group = test$group, FRUITY = test$FRUITY, score = test$score, set = "test"))
write.csv(out, "outputs/stage_b2_original_rf_scores.csv", row.names = FALSE)
print(m)
