import org.apache.spark.ml.{Pipeline, PipelineStage}
import org.apache.spark.ml.classification.{DecisionTreeClassifier, LogisticRegression, RandomForestClassifier}
import org.apache.spark.ml.evaluation.MulticlassClassificationEvaluator
import org.apache.spark.ml.feature.{Imputer, StandardScaler, VectorAssembler}
import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.functions._

object DiabetesPrediction {
  private val features = Array("Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age")
  private val positive = Set("Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "Age")

  private def clean(data: DataFrame): DataFrame = features.foldLeft(data) { (rows, name) =>
    val value = expr(s"try_cast($name as double)")
    val valid = if (positive(name)) value > 0 else value >= 0
    rows.withColumn(name, when(valid && (value < Double.PositiveInfinity), value))
  }

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder().appName("Diabetes Prediction").master("local[2]")
      .config("spark.sql.shuffle.partitions", "4").getOrCreate()
    import spark.implicits._

    try {
      spark.sparkContext.setLogLevel("ERROR")
      val raw = spark.read.option("header", "true").csv("data/diabetes.csv")
      val data = clean(raw).withColumn("Outcome", expr("try_cast(Outcome as double)"))
      val validLabel = coalesce($"Outcome".isin(0.0, 1.0), lit(false))
      val missing = features.map(name => count(when(col(name).isNull, 1)).as(name))

      println("Missing or invalid values before imputation")
      data.select((missing :+ count(when(!validLabel, 1)).as("InvalidOutcome")): _*).show(false)
      val Array(train, test) = data.filter(validLabel).randomSplit(Array(0.8, 0.2), 42L).map(_.cache())
      println(s"Training records: ${train.count()}, test records: ${test.count()}")

      val filled = features.map(_ + "_filled")
      val imputer = new Imputer().setStrategy("median").setInputCols(features).setOutputCols(filled)
      val assembler = new VectorAssembler().setInputCols(filled).setOutputCol("features")
      val scaler = new StandardScaler().setInputCol("features").setOutputCol("scaled_features")
      val classifiers: Seq[(String, PipelineStage)] = Seq(
        "Logistic Regression" -> new LogisticRegression().setLabelCol("Outcome").setFeaturesCol("scaled_features"),
        "Decision Tree" -> new DecisionTreeClassifier().setLabelCol("Outcome").setFeaturesCol("scaled_features").setSeed(42L),
        "Random Forest" -> new RandomForestClassifier().setLabelCol("Outcome").setFeaturesCol("scaled_features").setSeed(42L)
      )
      val evaluator = new MulticlassClassificationEvaluator().setLabelCol("Outcome").setMetricLabel(1.0)
      val metrics = Seq("accuracy", "precisionByLabel", "recallByLabel", "fMeasureByLabel")

      val results = classifiers.map { case (name, classifier) =>
        val model = new Pipeline().setStages(Array(imputer, assembler, scaler, classifier)).fit(train)
        val predictions = model.transform(test).select("Outcome", "prediction").cache()
        val scores = metrics.map(metric => evaluator.setMetricName(metric).evaluate(predictions))
        predictions.unpersist()
        (name, model, scores)
      }

      println("\nTest scores (precision, recall and F1 for Outcome = 1)")
      println(f"${"Model"}%-21s ${"Accuracy"}%9s ${"Precision"}%9s ${"Recall"}%9s ${"F1"}%9s")
      results.foreach { case (name, _, scores) =>
        println(f"$name%-21s" + scores.map(score => f" $score%9.4f").mkString)
      }

      val (bestName, bestModel, _) = results.maxBy(_._3.last)
      println(s"\nBest model by F1: $bestName")
      val newPatients = Seq(
        ("P1", 1.0, 98.0, 68.0, 24.0, 80.0, 24.5, 0.18, 25.0),
        ("P2", 4.0, 178.0, 86.0, 37.0, 230.0, 36.9, 0.92, 49.0),
        ("P3", 2.0, 128.0, 74.0, 28.0, 0.0, 31.2, 0.44, 35.0)
      ).toDF(("patient_id" +: features): _*)
      println("Predictions for synthetic patient records (0 or 1)")
      bestModel.transform(clean(newPatients)).select($"patient_id", $"prediction".cast("int").as("prediction"))
        .orderBy("patient_id").show(false)
    } finally spark.stop()
  }
}
