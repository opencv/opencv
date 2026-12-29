package org.opencv.android;

import java.util.ArrayDeque;

import org.opencv.R;

import android.content.Context;
import android.content.res.TypedArray;
import android.opengl.GLSurfaceView;
import android.util.AttributeSet;
import android.util.Log;
import android.view.SurfaceHolder;

public class CameraGLSurfaceView extends GLSurfaceView {

    private static final String LOGTAG = "CameraGLSurfaceView";

    public interface CameraTextureListener {
        /**
         * This method is invoked when camera preview has started. After this method is invoked
         * the frames will start to be delivered to client via the onCameraFrame() callback.
         * @param width -  the width of the frames that will be delivered
         * @param height - the height of the frames that will be delivered
         */
        public void onCameraViewStarted(int width, int height);

        /**
         * This method is invoked when camera preview has been stopped for some reason.
         * No frames will be delivered via onCameraFrame() callback after this method is called.
         */
        public void onCameraViewStopped();

        /**
         * This method is invoked when a new preview frame from Camera is ready.
         * @param texIn -  the OpenGL texture ID that contains frame in RGBA format
         * @param texOut - the OpenGL texture ID that can be used to store modified frame image t display
         * @param width -  the width of the frame
         * @param height - the height of the frame
         * @return `true` if `texOut` should be displayed, `false` - to show `texIn`
         */
        public boolean onCameraTexture(int texIn, int texOut, int width, int height);
    };

    private volatile CameraTextureListener mTexListener;
    private CameraGLRendererBase mRenderer;
    private final ArrayDeque<Runnable> mCameraEvents = new ArrayDeque<Runnable>();
    private Runnable mLastEventBeforeDetach;

    public CameraGLSurfaceView(Context context, AttributeSet attrs) {
        super(context, attrs);

        TypedArray styledAttrs = getContext().obtainStyledAttributes(attrs, R.styleable.CameraBridgeViewBase);
        int cameraIndex = styledAttrs.getInt(R.styleable.CameraBridgeViewBase_camera_id, -1);
        styledAttrs.recycle();

        if(android.os.Build.VERSION.SDK_INT >= 21)
            mRenderer = new Camera2Renderer(this);
        else
            mRenderer = new CameraRenderer(this);

        setEGLContextClientVersion(2);
        setRenderer(mRenderer);
        setRenderMode(GLSurfaceView.RENDERMODE_WHEN_DIRTY);
        setCameraIndex(cameraIndex);
    }

    public void setCameraTextureListener(CameraTextureListener texListener)
    {
        mTexListener = texListener;
    }

    public CameraTextureListener getCameraTextureListener()
    {
        return mTexListener;
    }

    /**
     * Queues a camera selection on the rendering thread. Returns without waiting for
     * the current camera to close or the selected camera to open. A disabled view
     * stays disabled until {@link #enableView()} is called.
     * @param cameraIndex the camera to use for preview
     */
    public void setCameraIndex(int cameraIndex) {
        mRenderer.setCameraIndex(cameraIndex);
    }

    /**
     * Queues new preview size limits on the rendering thread. Returns without waiting
     * for an active preview to restart. Changing the limits does not enable a disabled view.
     * @param maxWidth maximum preview width in pixels, or a nonpositive value for no limit
     * @param maxHeight maximum preview height in pixels, or a nonpositive value for no limit
     */
    public void setMaxCameraPreviewSize(int maxWidth, int maxHeight) {
        mRenderer.setMaxCameraPreviewSize(maxWidth, maxHeight);
    }

    @Override
    public void surfaceCreated(SurfaceHolder holder) {
        mRenderer.onWindowSurfaceCreated();
        super.surfaceCreated(holder);
    }

    @Override
    public void surfaceDestroyed(SurfaceHolder holder) {
        mRenderer.onWindowSurfaceDestroyed();
        super.surfaceDestroyed(holder);
    }

    // Keep commands posted while detached for the replacement rendering thread.
    void queueCameraEvent(Runnable event) {
        synchronized (mCameraEvents) {
            mCameraEvents.addLast(event);
            if (mCameraEvents.size() == 1 && mLastEventBeforeDetach == null)
                queueEvent(mDrainCameraEvents);
        }
    }

    private final Runnable mDrainCameraEvents = new Runnable() {
        @Override
        public void run() {
            while (true) {
                Runnable event;
                synchronized (mCameraEvents) {
                    // Keep the head queued so callbacks can append work without posting another drain.
                    event = mCameraEvents.getFirst();
                }
                event.run();
                synchronized (mCameraEvents) {
                    mCameraEvents.removeFirst();
                    if (event == mLastEventBeforeDetach || mCameraEvents.isEmpty())
                        return;
                }
            }
        }
    };

    @Override
    protected void onAttachedToWindow() {
        super.onAttachedToWindow();
        synchronized (mCameraEvents) {
            if (mLastEventBeforeDetach != null && !mCameraEvents.isEmpty())
                queueEvent(mDrainCameraEvents);
            mLastEventBeforeDetach = null;
        }
    }

    @Override
    protected void onDetachedFromWindow() {
        synchronized (mCameraEvents) {
            mRenderer.onWindowSurfaceDestroyed();
            // Stop the old thread's drain after teardown, even if a callback queues more work.
            mLastEventBeforeDetach = mCameraEvents.getLast();
        }
        // GLSurfaceView exits before draining its queue on detach. Pause it first.
        super.onPause();
        super.onDetachedFromWindow();
    }

    @Override
    public void surfaceChanged(SurfaceHolder holder, int format, int w, int h) {
        super.surfaceChanged(holder, format, w, h);
    }

    @Override
    public void onResume() {
        Log.i(LOGTAG, "onResume");
        mRenderer.onResume();
        super.onResume();
    }

    @Override
    public void onPause() {
        Log.i(LOGTAG, "onPause");
        mRenderer.onPause();
        super.onPause();
    }

    /**
     * Queues a request to enable preview on the rendering thread and returns without
     * waiting for the camera to open. Preview starts when the view is visible and
     * resumed and its rendering surface is ready.
     */
    public void enableView() {
        mRenderer.enableView();
    }

    /**
     * Queues a request to disable preview on the rendering thread and returns without
     * waiting for the camera to close.
     */
    public void disableView() {
        mRenderer.disableView();
    }
}
