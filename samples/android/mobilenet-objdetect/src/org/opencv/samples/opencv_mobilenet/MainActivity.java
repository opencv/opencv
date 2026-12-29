package org.opencv.samples.opencv_mobilenet;
/*
// snippet was added for Android tutorial
//! [mobilenet_tutorial_package]
package com.example.myapplication;
//! [mobilenet_tutorial_package]
*/
//! [mobilenet_tutorial]
import android.content.Context;
import android.content.res.AssetManager;
import android.os.Bundle;
import android.util.Log;
import android.widget.Toast;

import org.opencv.android.CameraActivity;
import org.opencv.android.CameraBridgeViewBase;
import org.opencv.android.CameraBridgeViewBase.CvCameraViewFrame;
import org.opencv.android.CameraBridgeViewBase.CvCameraViewListener2;
import org.opencv.android.OpenCVLoader;
import org.opencv.core.Mat;
import org.opencv.core.MatOfByte;
import org.opencv.core.Point;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.opencv.dnn.Net;
import org.opencv.dnn.Dnn;
import org.opencv.imgproc.Imgproc;

import java.io.InputStream;
import java.io.IOException;
import java.util.Collections;
import java.util.List;
import java.util.ArrayList;
import java.util.Locale;
import java.io.ByteArrayOutputStream;

public class MainActivity extends CameraActivity implements CvCameraViewListener2 {

    @Override
    public void onResume() {
        super.onResume();
        if (mOpenCvCameraView != null)
            mOpenCvCameraView.enableView();
    }

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        if (OpenCVLoader.initLocal()) {
            Log.i(TAG, "OpenCV loaded successfully");
        } else {
            Log.e(TAG, "OpenCV initialization failed!");
            (Toast.makeText(this, "OpenCV initialization failed!", Toast.LENGTH_LONG)).show();
            return;
        }

        //! [init_model_from_memory]
        // Load a single-file MobileNet-SSD ONNX model from res/raw/mobilenet.onnx.
        // The resource is resolved by name at runtime so the sample still builds when the
        // (optionally downloaded) model is absent; object detection is simply disabled then.
        int modelResId = getResources().getIdentifier("mobilenet", "raw", getPackageName());
        if (modelResId != 0)
            mModelBuffer = loadFileFromResource(modelResId);

        if (mModelBuffer == null) {
            Log.e(TAG, "MobileNet ONNX model (res/raw/mobilenet.onnx) not found - object detection disabled");
        } else {
            net = Dnn.readNetFromONNX(mModelBuffer);

            // Resolve the four detection outputs once, in a fixed order:
            // num_detections, detection_boxes, detection_scores, detection_classes.
            List<String> available = net.getUnconnectedOutLayersNames();
            outputNames = new ArrayList<>();
            for (String name : OUTPUT_NAMES) {
                String resolved = findOutputName(available, name);
                if (resolved == null) {
                    Log.e(TAG, "Required output '" + name + "' not found in " + available);
                    net = null;
                    break;
                }
                outputNames.add(resolved);
            }
            if (net != null)
                Log.i(TAG, "Network loaded successfully, outputs: " + outputNames);
        }
        //! [init_model_from_memory]

        setContentView(R.layout.activity_main);

        // Set up camera listener.
        mOpenCvCameraView = (CameraBridgeViewBase)findViewById(R.id.CameraView);
        mOpenCvCameraView.setVisibility(CameraBridgeViewBase.VISIBLE);
        mOpenCvCameraView.setCvCameraViewListener(this);
    }

    @Override
    public void onPause()
    {
        super.onPause();
        if (mOpenCvCameraView != null)
            mOpenCvCameraView.disableView();
    }

    @Override
    protected List<? extends CameraBridgeViewBase> getCameraViewList() {
        return Collections.singletonList(mOpenCvCameraView);
    }

    public void onDestroy() {
        super.onDestroy();
        if (mOpenCvCameraView != null)
            mOpenCvCameraView.disableView();

        if (mModelBuffer != null)
            mModelBuffer.release();
    }

    // Load a network.
    public void onCameraViewStarted(int width, int height) {
    }

    public Mat onCameraFrame(CvCameraViewFrame inputFrame) {
        final int IN_WIDTH = 300;
        final int IN_HEIGHT = 300;
        final double THRESHOLD = 0.2;

        // Get a new frame
        Log.d(TAG, "handle new frame!");
        Mat frame = inputFrame.rgba();
        if (net == null)
            return frame;

        //! [mobilenet_handle_frame]
        // Model input: uint8 RGB, NHWC layout [1, 300, 300, 3], no normalization.
        Mat resized = new Mat();
        Mat rgb = new Mat();
        Imgproc.resize(frame, resized, new Size(IN_WIDTH, IN_HEIGHT));
        Imgproc.cvtColor(resized, rgb, Imgproc.COLOR_RGBA2RGB);
        // rgb is continuous, so reshape() only changes the header and copies nothing.
        Mat blob = rgb.reshape(1, new int[]{1, IN_HEIGHT, IN_WIDTH, 3});

        // Forward image through network.
        net.setInput(blob);
        List<Mat> outputs = new ArrayList<>();
        net.forward(outputs, outputNames);

        // Outputs are in the order resolved in onCreate().
        Mat numDetections = outputs.get(0);
        Mat boxes = outputs.get(1).reshape(1, (int)(outputs.get(1).total() / 4));
        Mat scores = outputs.get(2).reshape(1, 1);
        Mat classes = outputs.get(3).reshape(1, 1);

        int cols = frame.cols();
        int rows = frame.rows();
        int count = (int)Math.round(numDetections.reshape(1, 1).get(0, 0)[0]);
        count = Math.max(0, Math.min(count, Math.min(boxes.rows(), (int)scores.total())));

        for (int i = 0; i < count; ++i) {
            double confidence = scores.get(0, i)[0];
            if (confidence > THRESHOLD) {
                int classId = (int)Math.round(classes.get(0, i)[0]);

                // Boxes are normalized [top, left, bottom, right].
                int top    = (int)(boxes.get(i, 0)[0] * rows);
                int left   = (int)(boxes.get(i, 1)[0] * cols);
                int bottom = (int)(boxes.get(i, 2)[0] * rows);
                int right  = (int)(boxes.get(i, 3)[0] * cols);

                // Draw rectangle around detected object.
                Imgproc.rectangle(frame, new Point(left, top), new Point(right, bottom),
                                  new Scalar(0, 255, 0, 255));
                String name = (classId >= 1 && classId <= classNames.length)
                        ? classNames[classId - 1] : "class " + classId;
                String label = name + ": " + String.format(Locale.ROOT, "%.2f", confidence);
                int[] baseLine = new int[1];
                Size labelSize = Imgproc.getTextSize(label, Imgproc.FONT_HERSHEY_SIMPLEX, 0.5, 1, baseLine);

                // Draw background for label.
                Imgproc.rectangle(frame, new Point(left, top - labelSize.height),
                                  new Point(left + labelSize.width, top + baseLine[0]),
                                  new Scalar(255, 255, 255, 255), Imgproc.FILLED);
                // Write class name and confidence.
                Imgproc.putText(frame, label, new Point(left, top),
                                Imgproc.FONT_HERSHEY_SIMPLEX, 0.5, new Scalar(0, 0, 0, 255));
            }
        }

        for (Mat output : outputs)
            output.release();
        boxes.release();
        scores.release();
        classes.release();
        blob.release();
        rgb.release();
        resized.release();
        //! [mobilenet_handle_frame]

        return frame;
    }

    private static String findOutputName(List<String> names, String expected) {
        for (String name : names) {
            if (name.toLowerCase(Locale.ROOT).contains(expected))
                return name;
        }
        return null;
    }

    public void onCameraViewStopped() {}

    //! [mobilenet_tutorial_resource]
    private MatOfByte loadFileFromResource(int id) {
        try (InputStream is = getResources().openRawResource(id);
             ByteArrayOutputStream buffer = new ByteArrayOutputStream()) {

            byte[] data = new byte[8192];
            int bytesRead;

            while ((bytesRead = is.read(data)) != -1) {
                buffer.write(data, 0, bytesRead);
            }

            byte[] modelData = buffer.toByteArray();

            Log.i(TAG, "Loaded ONNX model resource: "
                    + modelData.length + " bytes");

            return new MatOfByte(modelData);

        } catch (IOException e) {
            Log.e(TAG, "Failed to load ONNX model from resources", e);

            Toast.makeText(
                    this,
                    "Failed to load ONNX model!",
                    Toast.LENGTH_LONG
            ).show();

            return null;
        }
    }
    //! [mobilenet_tutorial_resource]

    private static final String TAG = "OpenCV-MobileNet";

    private MatOfByte            mModelBuffer;
    private Net                  net;
    private List<String>         outputNames;

    private static final String[] OUTPUT_NAMES = {
            "num_detections", "detection_boxes", "detection_scores", "detection_classes"};

    // COCO class names in this model's ID order (IDs start at 1),
    // see samples/data/dnn/object_detection_classes_coco.txt.
    private static final String[] classNames = {
            "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
            "traffic light", "fire hydrant", "street sign", "stop sign", "parking meter", "bench",
            "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
            "hat", "backpack", "umbrella", "shoe", "eye glasses", "handbag", "tie", "suitcase",
            "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
            "skateboard", "surfboard", "tennis racket", "bottle", "plate", "wine glass", "cup",
            "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli",
            "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed",
            "mirror", "dining table", "window", "desk", "toilet", "door", "tv", "laptop", "mouse",
            "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
            "refrigerator", "blender", "book", "clock", "vase", "scissors", "teddy bear",
            "hair drier", "toothbrush"
    };
    private CameraBridgeViewBase mOpenCvCameraView;
}
//! [mobilenet_tutorial]
