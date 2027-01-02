# Use the default multimedia output. No synthetic keypresses or foreground changes.
param([switch]$Identity,
      [ValidateRange(-1,100)][int]$Percent = -1,
      [ValidateSet('Read','On','Off')][string]$Mute)
$ErrorActionPreference = "Stop"
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
namespace PreAudio {
 [ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")] class Enumerator {}
 [ComImport, Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
 interface Devices {
  void EnumAudioEndpoints();
  void GetDefaultAudioEndpoint(int flow, int role, out Device device);
 }
 [ComImport, Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
 interface Device {
  void Activate(ref Guid iid, int context, IntPtr extra, [MarshalAs(UnmanagedType.IUnknown)] out object iface);
  void OpenPropertyStore();
  void GetId([MarshalAs(UnmanagedType.LPWStr)] out string id);
 }
 [ComImport, Guid("5CDF2C82-841E-4546-9722-0CF74078229A"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
 interface Endpoint {
  void Register(); void Unregister(); void Count(); void SetDb();
  void SetMasterVolumeLevelScalar(float value, IntPtr ctx);
  void GetDb(); void GetMasterVolumeLevelScalar(out float value);
  void SetChannelDb(); void SetChannelScalar(); void GetChannelDb(); void GetChannelScalar();
  void SetMute([MarshalAs(UnmanagedType.Bool)] bool muted, IntPtr ctx);
  void GetMute([MarshalAs(UnmanagedType.Bool)] out bool muted);
 }
 public static class Mixer {
  private static Endpoint DefaultOutput() {
    Device device; object raw;
    ((Devices)new Enumerator()).GetDefaultAudioEndpoint(0,1,out device);
    Guid id=typeof(Endpoint).GUID;
    device.Activate(ref id,23,IntPtr.Zero,out raw);
    return (Endpoint)raw;
  }
  public static string Identity() {
    Device device; string id;
    ((Devices)new Enumerator()).GetDefaultAudioEndpoint(0,1,out device);
    device.GetId(out id);
    return id;
  }
  public static int Mute(string mode) {
    Endpoint output=DefaultOutput(); bool muted;
    if(mode=="On" || mode=="Off")output.SetMute(mode=="On",IntPtr.Zero);
    output.GetMute(out muted);
    return muted ? 1 : 0;
  }
  public static int Level(int pct) {
    Endpoint volume=DefaultOutput(); float scalar;
    if(pct>=0)volume.SetMasterVolumeLevelScalar(pct/100f,IntPtr.Zero);
    volume.GetMasterVolumeLevelScalar(out scalar);
    return (int)Math.Round(scalar*100);
  }
 }
}
'@
if ($Identity) { [PreAudio.Mixer]::Identity(); exit 0 }
if ($Mute) { [PreAudio.Mixer]::Mute($Mute) } else { [PreAudio.Mixer]::Level($Percent) }
