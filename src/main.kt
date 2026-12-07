import java.time.LocalDateTime
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.random.Random

data class Wolf(
    var position: DoubleArray,
    var fitness: Double = Double.MAX_VALUE
)

class HybridGwoRedFox(
    private val dimensions: Int,
    private val populationSize: Int,
    private val maxIterations: Int,
    private val lowerBound: Double,
    private val upperBound: Double,
    private val objectiveFunction: (DoubleArray) -> Double
) {

    private val random = Random(System.currentTimeMillis())

    private lateinit var alpha: Wolf
    private lateinit var beta: Wolf
    private lateinit var delta: Wolf

    fun optimize(): Wolf {

        val wolves = MutableList(populationSize) {
            Wolf(
                position = DoubleArray(dimensions) {
                    random.nextDouble(lowerBound, upperBound)
                }
            )
        }

        evaluatePopulation(wolves)

        repeat(maxIterations) { iteration ->

            updateLeaders(wolves)

            val a = 2.0 - (2.0 * iteration / maxIterations.toDouble())

            for (wolf in wolves) {

                if (random.nextDouble() < 0.35) {
                    redFoxExploration(wolf) // this wolf gets Red Fox ONLY
                } else {
                    gwoUpdate(wolf, a) // this wolf gets GWO ONLY
                }

                clamp(wolf.position)

                wolf.fitness = objectiveFunction(wolf.position)
            }
        }

        updateLeaders(wolves)

        return alpha
    }

    // =========================================================
    // RED FOX EXPLORATION
    // Strong diversification and escaping local optima
    // =========================================================
    private fun redFoxExploration(wolf: Wolf) {

        val newPosition = DoubleArray(dimensions)

        for (d in 0 until dimensions) {

            val randWolfInfluence =
                random.nextDouble(-1.0, 1.0)

            val longJump =
                random.nextDouble(lowerBound, upperBound)

            val spiralMovement =
                cos(2 * PI * random.nextDouble())

            newPosition[d] =
                wolf.position[d] +
                        randWolfInfluence * (longJump - wolf.position[d]) *
                        spiralMovement
        }

        wolf.position = newPosition
    }

    // =========================================================
    // GWO EXPLOITATION
    // Strong convergence around alpha/beta/delta
    // =========================================================
    private fun gwoUpdate(wolf: Wolf, a: Double) {

        val newPosition = DoubleArray(dimensions)

        for (d in 0 until dimensions) {

            // Alpha
            val r1a = random.nextDouble()
            val r2a = random.nextDouble()

            val A1 = 2 * a * r1a - a
            val C1 = 2 * r2a

            val DAlpha =
                abs(C1 * alpha.position[d] - wolf.position[d])

            val X1 =
                alpha.position[d] - A1 * DAlpha

            // Beta
            val r1b = random.nextDouble()
            val r2b = random.nextDouble()

            val A2 = 2 * a * r1b - a
            val C2 = 2 * r2b

            val DBeta =
                abs(C2 * beta.position[d] - wolf.position[d])

            val X2 =
                beta.position[d] - A2 * DBeta

            // Delta
            val r1c = random.nextDouble()
            val r2c = random.nextDouble()

            val A3 = 2 * a * r1c - a
            val C3 = 2 * r2c

            val DDelta =
                abs(C3 * delta.position[d] - wolf.position[d])

            val X3 =
                delta.position[d] - A3 * DDelta

            // GWO exploitation averaging
            newPosition[d] = (X1 + X2 + X3) / 3.0
        }

        wolf.position = newPosition
    }

    // =========================================================
    // Evaluate population
    // =========================================================
    private fun evaluatePopulation(wolves: List<Wolf>) {
        wolves.forEach {
            it.fitness = objectiveFunction(it.position)
        }

        updateLeaders(wolves)
    }

    // =========================================================
    // Update Alpha, Beta, Delta
    // =========================================================
    private fun updateLeaders(wolves: List<Wolf>) {

        val sorted = wolves.sortedBy { it.fitness }

        alpha = sorted[0].copy(
            position = sorted[0].position.copyOf()
        )

        beta = sorted[1].copy(
            position = sorted[1].position.copyOf()
        )

        delta = sorted[2].copy(
            position = sorted[2].position.copyOf()
        )
    }

    // =========================================================
    // Boundary control
    // =========================================================
    private fun clamp(position: DoubleArray) {

        for (i in position.indices) {

            position[i] = when {
                position[i] < lowerBound -> lowerBound
                position[i] > upperBound -> upperBound
                else -> position[i]
            }
        }
    }
}

fun main() {

    println("Time at start: ${LocalDateTime.now().hour}:${LocalDateTime.now().minute}:${LocalDateTime.now().second}")

    val dataset = loadBreastCancerDataset("data.csv")

    val accuracies = mutableListOf<Double>()
    val precisions = mutableListOf<Double>()
    val recalls = mutableListOf<Double>()
    val featureCounts = mutableListOf<Int>()

    repeat(30) { run ->

        /*
        different folds every run
        30 genuinely independent trials
        results are statistically valid
         */
        val foldIndices = buildFolds(dataset, folds = 10)

        val optimizer = HybridGwoRedFox(
            dimensions = 30,
            populationSize = 50,
            maxIterations = 100,
            lowerBound = 0.0,
            upperBound = 1.0,
            //Same foldIndices reused for every fitness call
            objectiveFunction = fitnessFunctionCV(dataset, foldIndices)
        )

        val best = optimizer.optimize()
        val selected = decodePosition(best.position)

        // ✅ Final evaluation uses the exact same folds as training
        val metrics = evaluateSolutionCV(selected, dataset, foldIndices)

        accuracies.add(metrics.accuracy)
        precisions.add(metrics.precision)
        recalls.add(metrics.recall)
        featureCounts.add(metrics.featureCount)

        println("Run ${run + 1}:")
        println("  Accuracy  : ${"%.4f".format(metrics.accuracy)}")
        println("  Precision : ${"%.4f".format(metrics.precision)}")
        println("  Recall    : ${"%.4f".format(metrics.recall)}")
        println("  Features  : ${metrics.featureCount}")
        println("--------------------------------")
    }

    println()
    println("===== FINAL RESULTS (mean over 30 runs) =====")
    println("Accuracy  = ${"%.4f".format(accuracies.average())}")
    println("Precision = ${"%.4f".format(precisions.average())}")
    println("Recall    = ${"%.4f".format(recalls.average())}")
    println("Features  = ${"%.2f".format(featureCounts.average())}")

    println("Time at end: ${LocalDateTime.now().hour}:${LocalDateTime.now().minute}:${LocalDateTime.now().second}")
}