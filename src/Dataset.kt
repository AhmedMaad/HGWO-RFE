import java.io.FileReader


data class Sample(
    val features: DoubleArray, // 30 features
    val label: Int // Benign or Malignant
)


fun loadBreastCancerDataset(path: String): List<Sample> {

    val dataset = mutableListOf<Sample>()

    FileReader(path)
        .readLines()
        .drop(1) // Skip header
        .forEachIndexed { _, line ->

            val tokens = line.split(",")

            // Wisconsin dataset:
            // M = malignant = cancerous
            // B = benign = not cancerous
            val label =
                if (tokens[1] == "M") 1 else 0

            val features =
                tokens
                    .subList(2, 32)
                    .map { it.toDouble() }
                    .toDoubleArray()

            dataset.add(
                Sample(
                    features = features,
                    label = label
                )
            )
        }

    return dataset
}

fun decodePosition(position: DoubleArray): List<Int> {

    val selected = mutableListOf<Int>()

    for (i in position.indices)
        if (position[i] > 0.5)
            selected.add(i)
    return selected
}