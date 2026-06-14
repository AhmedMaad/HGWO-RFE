import jdk.internal.platform.Metrics
import kotlin.math.sqrt

fun euclidean(a: DoubleArray, b: DoubleArray): Double {
    var sum = 0.0
    for (i in a.indices) {
        sum += (a[i] - b[i]) * (a[i] - b[i])
    }
    return sqrt(sum)
}

fun predictKNN(sample: Sample, train: List<Sample>, k: Int = 3): Int {

    val sorted = train.sortedBy {
        euclidean(it.features, sample.features)
    }

    val neighbors = sorted.take(k)

    val ones = neighbors.count { it.label == 1 }
    val zeros = k - ones

    return if (ones > zeros) 1 else 0
}

fun fitnessFunction(dataset: List<Sample>): (DoubleArray) -> Double {

    return { position ->

        val selected =
            decodePosition(position)

        if (selected.isEmpty()) {

            Double.MAX_VALUE

        } else {

            // build reduced dataset
            val reduced = dataset.map {

                val newFeatures =
                    selected
                        .map { i -> it.features[i] }
                        .toDoubleArray()

                Sample(
                    newFeatures,
                    it.label
                )
            }

            //Shuffling before test/train
            val shuffled = reduced.shuffled()

            // train/test split
            val split = (reduced.size * 0.8).toInt()

            val train = shuffled.take(split)

            val test = shuffled.drop(split)

            var correct = 0

            for (t in test) {

                val pred =
                    predictKNN(t, train)

                if (pred == t.label) {
                    correct++
                }
            }

            val accuracy =
                correct.toDouble() / test.size

            // minimize error
            1.0 - accuracy
        }
    }
}