// SPDX-License-Identifier: Apache-2.0
using System;
using System.Diagnostics;
using System.IO;
using System.Net;
using System.Net.NetworkInformation;
using System.Web.Script.Serialization;

namespace VoxPanel
{
    public sealed class Settings
    {
        public string TaskName { get; set; }
        public int Port { get; set; }

        public static Settings Load()
        {
            var path = Path.Combine(AppDomain.CurrentDomain.BaseDirectory, "panel.json");
            var config = new JavaScriptSerializer().Deserialize<Settings>(File.ReadAllText(path));
            if (config.Port < 1 || config.Port > 65535 || String.IsNullOrWhiteSpace(config.TaskName)
                || config.TaskName.Length > 235 || config.TaskName.IndexOfAny(new[] { '"', '\r', '\n' }) >= 0
                || config.TaskName.EndsWith(@"\"))
                throw new InvalidDataException("请检查 panel.json 中的任务名称和端口。");
            return config;
        }
    }

    // Read only the counters needed by the panel. Never display the voices or raw response.
    public sealed class Health
    {
        public string model { get; set; }
        public string status { get; set; }
        public string version { get; set; }
        public int pid { get; set; }
        public bool? busy { get; set; }
        public int? queued { get; set; }
        public int? jobs { get; set; }
        public int? failures { get; set; }
        public int? reserved_mib { get; set; }
        public bool disabled { get; set; }
    }

    public enum Mode { Offline, Starting, Idle, Busy, Blocked }

    public sealed class State
    {
        public Mode Mode;
        public Health Health;
        public string Notice;
        public static State Resolve(int task, Health h, bool closed)
        {
            var result = new State { Mode = Mode.Blocked };
            if (task == 1) result.Notice = "计划任务已禁用，请在任务计划程序中启用。";
            else if (task == 3 && closed) result.Mode = Mode.Offline;
            else if (task == 2 || (task == 4 && closed)) result.Mode = Mode.Starting;
            else if (task != 4) result.Notice = "任务与端口状态不一致，请检查任务和端口。";
            else if (h == null || h.model != "VoxCPM2" || h.pid <= 0)
                result.Notice = "无法确认本机语音服务，请检查端口。";
            else if (h.status == "loading") result.Mode = Mode.Starting;
            else if (h.status != "ready" || !h.busy.HasValue || !h.queued.HasValue || h.queued < 0)
                result.Notice = "服务状态不完整，已暂停操作。";
            else
            {
                result.Health = h;
                result.Mode = h.busy.Value || h.queued.Value > 0 ? Mode.Busy : Mode.Idle;
                if (h.disabled) result.Notice = "CUDA 图加速已停用，请检查服务日志。";
            }
            return result;
        }
    }

    public sealed class Controller
    {
        readonly Settings config;
        public Controller(Settings config) { this.config = config; }

        dynamic GetTask()
        {
            dynamic scheduler = Activator.CreateInstance(Type.GetTypeFromProgID("Schedule.Service", true));
            scheduler.Connect();
            return scheduler.GetFolder(@"\").GetTask(config.TaskName);
        }

        public State Read()
        {
            int task = (int)GetTask().State;
            // A closed loopback port can take several seconds to reject a connection
            // on Windows. A timeout on an occupied port must not allow a second start.
            var listeners = IPGlobalProperties.GetIPGlobalProperties().GetActiveTcpListeners();
            if (!Array.Exists(listeners, ep => ep.Port == config.Port &&
                (ep.Address.Equals(IPAddress.Loopback) || ep.Address.Equals(IPAddress.Any)
                    || ep.Address.Equals(IPAddress.IPv6Any))))
                return State.Resolve(task, null, true);
            var request = WebRequest.CreateHttp("http://127.0.0.1:" + config.Port + "/health");
            request.Proxy = null;
            request.Timeout = request.ReadWriteTimeout = 1500;
            request.AllowAutoRedirect = request.KeepAlive = false;
            HttpWebResponse response;
            try { response = (HttpWebResponse)request.GetResponse(); }
            catch (WebException ex)
            {
                response = ex.Response as HttpWebResponse;
                if (response == null) return State.Resolve(task, null, false);
            }
            using (response)
            {
                if (response.StatusCode != HttpStatusCode.OK && response.StatusCode != HttpStatusCode.ServiceUnavailable)
                    return State.Resolve(task, null, false);
                using (var reader = new StreamReader(response.GetResponseStream()))
                {
                    var h = new JavaScriptSerializer().Deserialize<Health>(reader.ReadToEnd());
                    return State.Resolve(task, h, false);
                }
            }
        }

        public void Change(bool start, int expectedPid)
        {
            // Recheck after confirmation. Never terminate a PID or launch another Python process.
            State state = Read();
            if (start ? state.Mode != Mode.Offline :
                state.Mode != Mode.Idle || state.Health.pid != expectedPid)
                throw new InvalidOperationException("服务状态已变化，已取消操作。");
            dynamic task = GetTask();
            try
            {
                if (start) task.Run(null);
                else task.Stop(0);
            }
            catch (Exception e)
            {
                if (e.HResult != unchecked((int)0x80070005)) throw;
                // A boot task may be readable but require administrator consent to control.
                var command = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, "schtasks.exe"),
                    (start ? "/Run" : "/End") + " /TN \"" + config.TaskName + "\"");
                command.UseShellExecute = true;
                command.Verb = "runas";
                command.WindowStyle = ProcessWindowStyle.Hidden;
                using (var process = Process.Start(command))
                {
                    if (!process.WaitForExit(15000) || process.ExitCode != 0)
                        throw new InvalidOperationException("Windows 未能执行操作，请检查任务权限。");
                }
            }
        }
    }

    public sealed class Gpu
    {
        public string Name;
        public int Total, Free;

        public static Gpu Read()
        {
            try
            {
                var info = new ProcessStartInfo(Path.Combine(Environment.SystemDirectory, "nvidia-smi.exe"),
                    "-i 0 --query-gpu=name,memory.total,memory.free --format=csv,noheader,nounits");
                info.UseShellExecute = false;
                info.CreateNoWindow = true;
                info.RedirectStandardOutput = true;
                using (var p = Process.Start(info))
                {
                    if (!p.WaitForExit(2200)) { p.Kill(); return null; }
                    var parts = p.StandardOutput.ReadToEnd().Trim().Split(',');
                    int total, free;
                    if (p.ExitCode == 0 && parts.Length == 3 && Int32.TryParse(parts[1], out total)
                        && Int32.TryParse(parts[2], out free) && total > 0 && free >= 0 && free <= total)
                        return new Gpu {
                            Name = parts[0].Replace("NVIDIA GeForce ", "").Replace(" Laptop GPU", " Laptop"),
                            Total = total, Free = free
                        };
                }
            }
            catch (System.ComponentModel.Win32Exception) { }
            catch (InvalidOperationException) { }
            return null;
        }
    }
}
