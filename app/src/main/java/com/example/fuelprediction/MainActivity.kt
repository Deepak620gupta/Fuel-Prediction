package com.example.fuelprediction


import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.input.KeyboardType
import androidx.compose.ui.unit.dp
import org.tensorflow.lite.Interpreter
import java.io.FileInputStream
import java.io.IOException
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel

class MainActivity : ComponentActivity() {

    private val mean = floatArrayOf(
        5.477707f, 195.318471f, 104.869427f, 2990.251592f,
        15.559236f, 75.898089f, 1.573248f, 0.624204f, 0.178344f
    )

    private val std = floatArrayOf(
        1.699788f, 104.331589f, 38.096214f, 843.898596f,
        2.789230f, 3.675642f, 0.800988f, 0.485101f, 0.383413f
    )

    private var interpreter: Interpreter? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        interpreter = Interpreter(loadModelFile())

        setContent {
            MaterialTheme {
                MPGScreen()
            }
        }
    }

    @Composable
    fun MPGScreen() {
        val scrollState = rememberScrollState()

        var cylinders by remember { mutableStateOf("") }
        var displacement by remember { mutableStateOf("") }
        var horsepower by remember { mutableStateOf("") }
        var weight by remember { mutableStateOf("") }
        var acceleration by remember { mutableStateOf("") }
        var modelYear by remember { mutableStateOf("") }
        var originIndex by remember { mutableStateOf(0) }
        var result by remember { mutableStateOf("") }

        val origins = listOf("USA", "Europe", "Japan")

        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(16.dp)
                .verticalScroll(scrollState),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {

            InputField("Cylinders", cylinders) { cylinders = it }
            InputField("Displacement", displacement) { displacement = it }
            InputField("Horse Power", horsepower) { horsepower = it }
            InputField("Weight", weight) { weight = it }
            InputField("Acceleration", acceleration) { acceleration = it }
            InputField("Model Year", modelYear) { modelYear = it }

            OriginDropdown(origins, originIndex) {
                originIndex = it
            }

            Button(
                modifier = Modifier.fillMaxWidth(),
                onClick = {
                    val inputs = prepareInput(
                        cylinders.toFloat(),
                        displacement.toFloat(),
                        horsepower.toFloat(),
                        weight.toFloat(),
                        acceleration.toFloat(),
                        modelYear.toFloat(),
                        originIndex
                    )

                    val mpg = doInference(inputs)
                    result = String.format("%.2f MPG", mpg)
                }
            ) {
                Text("Predict MPG")
            }

            if (result.isNotEmpty()) {
                Text(
                    text = result,
                    style = MaterialTheme.typography.headlineMedium,
                    modifier = Modifier.align(Alignment.CenterHorizontally)
                )
            }
        }
    }

    @Composable
    fun InputField(label: String, value: String, onChange: (String) -> Unit) {
        OutlinedTextField(
            value = value,
            onValueChange = onChange,
            label = { Text(label) },
            keyboardOptions = KeyboardOptions(keyboardType = KeyboardType.Number),
            modifier = Modifier.fillMaxWidth()
        )
    }

    @Composable
    fun OriginDropdown(options: List<String>, selectedIndex: Int, onSelect: (Int) -> Unit) {
        var expanded by remember { mutableStateOf(false) }

        Box {
            OutlinedButton(onClick = { expanded = true }) {
                Text(options[selectedIndex])
            }

            DropdownMenu(expanded = expanded, onDismissRequest = { expanded = false }) {
                options.forEachIndexed { index, text ->
                    DropdownMenuItem(
                        text = { Text(text) },
                        onClick = {
                            onSelect(index)
                            expanded = false
                        }
                    )
                }
            }
        }
    }

    private fun prepareInput(
        c: Float,
        d: Float,
        h: Float,
        w: Float,
        a: Float,
        m: Float,
        origin: Int
    ): Array<FloatArray> {

        val originA = if (origin == 0) 1f else 0f
        val originB = if (origin == 1) 1f else 0f
        val originC = if (origin == 2) 1f else 0f

        val input = FloatArray(9)
        input[0] = (c - mean[0]) / std[0]
        input[1] = (d - mean[1]) / std[1]
        input[2] = (h - mean[2]) / std[2]
        input[3] = (w - mean[3]) / std[3]
        input[4] = (a - mean[4]) / std[4]
        input[5] = (m - mean[5]) / std[5]
        input[6] = (originA - mean[6]) / std[6]
        input[7] = (originB - mean[7]) / std[7]
        input[8] = (originC - mean[8]) / std[8]

        return arrayOf(input)
    }

    private fun doInference(input: Array<FloatArray>): Float {
        val output = Array(1) { FloatArray(1) }
        interpreter?.run(input, output)
        return output[0][0]
    }

    private fun loadModelFile(): MappedByteBuffer {
        val fileDescriptor = assets.openFd("automobile.tflite")
        val inputStream = FileInputStream(fileDescriptor.fileDescriptor)
        val channel = inputStream.channel
        return channel.map(
            FileChannel.MapMode.READ_ONLY,
            fileDescriptor.startOffset,
            fileDescriptor.length
        )
    }
}

