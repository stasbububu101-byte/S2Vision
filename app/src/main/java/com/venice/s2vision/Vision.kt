package com.venice.s2vision

import android.graphics.Bitmap
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc

object Vision {

    data class Box(val l: Float, val t: Float, val r: Float, val b: Float) {
        val cx: Float get() = (l + r) / 2f
        val cy: Float get() = (t + b) / 2f
        val area: Float get() = (r - l) * (b - t)
    }

    private val rgba = Mat()
    private val gray = Mat()
    private val prevGray = Mat()
    private var hasPrev = false
    private val diff = Mat()
    private val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(5.0, 5.0))

    @Synchronized
fun detect(
    bmp: Bitmap,
    minArea: Double,
    hMin: Int = 0, sMin: Int = 0, vMin: Int = 0,
    hMax: Int = 0, sMax: Int = 0, vMax: Int = 0
): List<Box> {
        Utils.bitmapToMat(bmp, rgba)
        Imgproc.cvtColor(rgba, gray, Imgproc.COLOR_RGBA2GRAY)
        Imgproc.GaussianBlur(gray, gray, Size(5.0, 5.0), 0.0)

        if (!hasPrev) {
            gray.copyTo(prevGray)
            hasPrev = true
            return emptyList()
        }

        // Разница между текущим и предыдущим кадром
        Core.absdiff(gray, prevGray, diff)
        gray.copyTo(prevGray)

        Imgproc.threshold(diff, diff, 25.0, 255.0, Imgproc.THRESH_BINARY)
        Imgproc.morphologyEx(diff, diff, Imgproc.MORPH_DILATE, kernel)
        Imgproc.morphologyEx(diff, diff, Imgproc.MORPH_CLOSE, kernel)

        val contours = ArrayList<MatOfPoint>()
        Imgproc.findContours(
            diff,
            contours,
            Mat(),
            Imgproc.RETR_EXTERNAL,
            Imgproc.CHAIN_APPROX_SIMPLE
        )

        val out = ArrayList<Box>()
        for (c in contours) {
            val r = Imgproc.boundingRect(c)
            // Фильтр: площадь + вытянутость по вертикали (силуэт игрока)
            if (r.area() >= minArea && r.height >= r.width * 0.8) {
                out.add(Box(r.x.toFloat(), r.y.toFloat(), (r.x + r.width).toFloat(), (r.y + r.height).toFloat()))
            }
            c.release()
        }
        return out
    }
}
