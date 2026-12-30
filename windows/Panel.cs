// SPDX-License-Identifier: Apache-2.0
using System;
using System.ComponentModel;
using System.IO;
using System.Reflection;
using System.Threading;
using System.Threading.Tasks;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Input;
using System.Windows.Markup;
using System.Windows.Media;
using System.Windows.Shapes;
using System.Windows.Threading;
using Forms = System.Windows.Forms;

namespace VoxPanel
{
    public sealed class Panel
    {
        public readonly Window Window;
        readonly Controller service;
        readonly DispatcherTimer timer = new DispatcherTimer();
        readonly Forms.NotifyIcon tray = new Forms.NotifyIcon();
        State current;
        bool pending, changing, positioned, quitting;
        bool? waitingForStart;
        DateTime deadline, loadingSince;
        string message;
        DateTime clearAt;

        T Find<T>(string name) where T : FrameworkElement { return (T)Window.FindName(name); }
        TextBlock Text(string name) { return Find<TextBlock>(name); }
        static Brush Color(string hex) { return (Brush)new BrushConverter().ConvertFromString(hex); }
        static string GiB(int mib) { return (mib / 1024.0).ToString("0.00") + " GiB"; }

        public Panel(Settings config)
        {
            service = new Controller(config);
            using (Stream xaml = Assembly.GetExecutingAssembly().GetManifestResourceStream("Panel.xaml"))
                Window = (Window)XamlReader.Load(xaml);
            Text("Endpoint").Text = "127.0.0.1:" + config.Port;
            Find<Grid>("Header").MouseLeftButtonDown += (s, e) => Window.DragMove();
            Find<Button>("Hide").Click += (s, e) => Window.Hide();
            Window.KeyDown += (s, e) => { if (e.Key == Key.Escape) Window.Hide(); };
            Window.Closing += (s, e) => {
                if (!quitting) { e.Cancel = true; Window.Hide(); }
            };
            Window.SizeChanged += (s, e) => {
                var area = SystemParameters.WorkArea;
                if (!positioned) Window.Left = area.Right - Window.Width - 4;
                if (!positioned || Window.Top + e.NewSize.Height > area.Bottom)
                    Window.Top = Math.Max(area.Top, area.Bottom - e.NewSize.Height - 4);
                positioned = true;
            };
            Find<Button>("Action").IsEnabled = false;
            Find<Button>("Action").Click += (s, e) => Toggle();
            Find<Button>("Details").Click += (s, e) => Copy();
            Window.IsVisibleChanged += (s, e) => {
                if (Window.IsVisible) { timer.Start(); Refresh(); }
                else timer.Stop();
            };
            timer.Interval = TimeSpan.FromSeconds(3);
            timer.Tick += (s, e) => Refresh();
        }

        public void Run()
        {
            tray.Icon = System.Drawing.Icon.ExtractAssociatedIcon(Assembly.GetExecutingAssembly().Location);
            tray.Text = "VoxCPM2";
            tray.MouseClick += (s, e) => { if (e.Button == Forms.MouseButtons.Left) Show(); };
            var menu = new Forms.ContextMenuStrip();
            menu.Items.Add("打开控制面板", null, (s, e) => Show());
            menu.Items.Add("退出面板（保留服务）", null, (s, e) => {
                quitting = true;
                Application.Current.Shutdown();
            });
            tray.ContextMenuStrip = menu;
            tray.Visible = true;
            Application.Current.Exit += (s, e) => { tray.Dispose(); menu.Dispose(); };
            Show();
        }

        public void Show()
        {
            Window.Show();
            Window.Activate();
        }

        void Message(string text)
        {
            message = text;
            clearAt = DateTime.UtcNow.AddSeconds(8);
            Notice(text);
        }

        void Notice(string text)
        {
            var label = Text("Notice");
            label.Text = text;
            label.Visibility = String.IsNullOrEmpty(text) ? Visibility.Collapsed : Visibility.Visible;
        }

        void Copy()
        {
            try
            {
                string version = current == null || current.Health == null ? "" : current.Health.version;
                Clipboard.SetText(String.Format("VoxCPM2 {0} · {1} · {2}\n已完成 {3} · 排队 {4} · 失败 {5}\n{6} · {7} · {8}",
                    version, Text("Endpoint").Text, Text("Status").Text, Text("Jobs").Text,
                    Text("Queued").Text, Text("Failures").Text, Text("Device").Text,
                    Text("Reserved").Text, Text("Available").Text));
                Message("已复制服务状态。");
            }
            catch (System.Runtime.InteropServices.ExternalException) { Message("剪贴板正忙，请重试。"); }
        }

        public void Render(State state, Gpu gpu)
        {
            current = state;
            Health h = state.Health;
            bool ready = h != null;
            var action = Find<Button>("Action");
            var now = DateTime.UtcNow;
            string status, fg, bg;
            string hint = state.Notice;
            if (state.Mode != Mode.Starting) loadingSince = now;
            if (waitingForStart.HasValue)
            {
                if (waitingForStart.Value ? ready : state.Mode == Mode.Offline) waitingForStart = null;
                else if (now > deadline)
                {
                    Message("状态切换超时，请检查计划任务。");
                    waitingForStart = null;
                }
            }
            bool loading = state.Mode == Mode.Starting || waitingForStart == true;
            bool stopping = waitingForStart == false;
            if (stopping || loading)
            {
                status = stopping ? "停止中" : "启动中";
                fg = "#93530C"; bg = "#FFF2DC";
                if (loadingSince == default(DateTime)) loadingSince = now;
                if (loading && (now - loadingSince).TotalSeconds > 180)
                    hint = "模型长时间未就绪，请检查启动日志。";
            }
            else if (ready)
            {
                status = state.Mode == Mode.Busy ? "合成中" : "运行中";
                fg = "#067556"; bg = "#DEF8ED";
            }
            else
            {
                status = state.Mode == Mode.Offline ? "已停止" : "需检查";
                fg = "#59647E"; bg = "#EDF0F6";
            }
            Text("Status").Text = status;
            Text("Status").Foreground = Find<Ellipse>("Light").Fill = Color(fg);
            Find<Border>("Badge").Background = Color(bg);
            Text("Jobs").Text = ready && h.jobs.HasValue ? h.jobs.ToString() : "—";
            Text("Failures").Text = ready && h.failures.HasValue ? h.failures.ToString() : "—";
            Text("Queued").Text = ready ? h.queued.ToString() : "—";
            Text("Device").Text = gpu == null ? "整卡数据不可用" : gpu.Name + "  ·  " + (gpu.Total / 1024.0).ToString("0.#") + " GiB";
            int? reserved = ready ? h.reserved_mib : null;
            Text("Reserved").Text = "服务预留  " + (reserved.HasValue ? GiB(reserved.Value) : "—");
            Text("Available").Text = "可用  " + (gpu == null ? "—" : GiB(gpu.Free));
            double width = Window.Width - 76;
            double used = gpu == null ? 0 : width * (gpu.Total - gpu.Free) / gpu.Total;
            Find<Border>("Used").Width = used;
            Find<Border>("Model").Width = gpu == null ? 0 : Math.Max(0, Math.Min(used, width * reserved.GetValueOrDefault() / gpu.Total));
            bool offline = state.Mode == Mode.Offline;
            action.IsEnabled = !changing && !waitingForStart.HasValue && (offline || state.Mode == Mode.Idle);
            action.Background = Color(offline ? "#5046DA" : ready ? "#FFEAEB" : "#E8ECF4");
            action.Foreground = Color(offline ? "#FFFFFF" : ready ? "#B02038" : "#41516B");
            Text("ActionText").Text = stopping || loading ? status + "…" : offline ? "启动服务" :
                state.Mode == Mode.Busy ? "合成中，暂不可停" : ready ? "停止服务" : "暂不可用";
            Notice(now < clearAt ? message : hint);
        }

        async void Refresh()
        {
            if (pending || changing) return;
            pending = true;
            try
            {
                var data = await Task.Run(() => Tuple.Create(service.Read(), Gpu.Read()));
                Render(data.Item1, data.Item2);
            }
            catch (Exception ex)
            {
                Render(new State { Mode = Mode.Blocked, Notice =
                    "无法读取计划任务或本机状态，请检查配置及权限。 (" + ex.HResult.ToString("X8") + ")" }, null);
            }
            finally { pending = false; }
        }

        async void Toggle()
        {
            if (changing || current == null || waitingForStart.HasValue) return;
            bool start = current.Mode == Mode.Offline;
            if (!start && current.Mode != Mode.Idle) return;
            int pid = start ? 0 : current.Health.pid;
            if (!start && MessageBox.Show(Window, "停止后，所有使用此服务的应用都将暂停语音合成。\n确定停止 VoxCPM2 吗？",
                "停止语音服务", MessageBoxButton.YesNo, MessageBoxImage.Question, MessageBoxResult.No) != MessageBoxResult.Yes) return;
            var button = Find<Button>("Action");
            changing = true;
            button.IsEnabled = false;
            // Wait for the last display refresh before sending a command.
            while (pending) await Task.Delay(60);
            pending = true;
            try
            {
                clearAt = DateTime.MinValue;
                Text("ActionText").Text = start ? "正在启动…" : "正在停止…";
                await Task.Run(() => service.Change(start, pid));
                waitingForStart = start;
                deadline = DateTime.UtcNow.AddSeconds(start ? 180 : 25);
            }
            catch (Win32Exception e) { Message(e.NativeErrorCode == 1223 ? "已取消操作。" : "Windows 未能执行操作。"); }
            catch (InvalidOperationException e) { Message(e.Message); }
            catch (Exception e) { Message("操作失败，请检查计划任务。 (" + e.HResult.ToString("X8") + ")"); }
            finally { changing = false; pending = false; Refresh(); }
        }
    }

    public static class Entry
    {
        [STAThread]
        public static void Main()
        {
            try
            {
                Settings config = Settings.Load();
                bool first;
                using (var wake = new EventWaitHandle(false, EventResetMode.AutoReset,
                    @"Local\VoxCPM2Panel-" + config.Port, out first))
                {
                    if (!first) { wake.Set(); return; }
                    var app = new Application { ShutdownMode = ShutdownMode.OnExplicitShutdown };
                    var panel = new Panel(config);
                    var signal = ThreadPool.RegisterWaitForSingleObject(wake, (state, timedOut) =>
                        app.Dispatcher.BeginInvoke(new Action(panel.Show)), null, -1, false);
                    app.Startup += (s, e) => panel.Run();
                    app.Run();
                    signal.Unregister(null);
                }
            }
            catch (Exception e) { MessageBox.Show(e.GetBaseException().Message, "VoxCPM2"); }
        }
    }
}
