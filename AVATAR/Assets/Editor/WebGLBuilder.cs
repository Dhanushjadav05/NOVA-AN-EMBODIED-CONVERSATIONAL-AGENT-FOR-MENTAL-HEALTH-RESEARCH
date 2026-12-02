using System;
using System.IO;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEngine;

public class WebGLBuilder
{
    public static void Build()
    {
        string[] scenes = { "Assets/Scenes/SampleScene.unity" };
        string buildPath = "dashboard/public/unity";

        PlayerSettings.WebGL.compressionFormat = WebGLCompressionFormat.Disabled;
        PlayerSettings.WebGL.emscriptenArgs = "--no-wasm-opt";
        PlayerSettings.WebGL.decompressionFallback = false;

        BuildPlayerOptions buildPlayerOptions = new BuildPlayerOptions();
        buildPlayerOptions.scenes = scenes;
        buildPlayerOptions.locationPathName = buildPath;
        buildPlayerOptions.target = BuildTarget.WebGL;
        buildPlayerOptions.options = BuildOptions.None;

        Debug.Log("[WebGLBuilder] Starting WebGL Build to " + buildPath + " with --no-wasm-opt ...");
        BuildReport report = BuildPipeline.BuildPlayer(buildPlayerOptions);
        BuildSummary summary = report.summary;

        if (summary.result == BuildResult.Succeeded)
        {
            Debug.Log($"[WebGLBuilder] SUCCESS! Total size: {summary.totalSize} bytes in {summary.totalTime.TotalSeconds:F1}s");

            string masterHtml = Path.Combine(Directory.GetCurrentDirectory(), "dashboard/public/unity_master.html");
            if (File.Exists(masterHtml))
            {
                File.Copy(masterHtml, Path.Combine(Directory.GetCurrentDirectory(), "dashboard/public/unity/index.html"), true);
                string distHtml = Path.Combine(Directory.GetCurrentDirectory(), "dashboard/dist/unity/index.html");
                if (Directory.Exists(Path.GetDirectoryName(distHtml)))
                {
                    File.Copy(masterHtml, distHtml, true);
                }
                Debug.Log("[WebGLBuilder] Restored custom index.html with messaging bridge.");
            }
        }
        else
        {
            Debug.LogError($"[WebGLBuilder] FAILED with status: {summary.result}, errors: {summary.totalErrors}");
            EditorApplication.Exit(1);
        }
    }
}
