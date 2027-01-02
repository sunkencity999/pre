# Use the default multimedia output. No synthetic keypresses or foreground changes.
param([ValidateRange(-1,100)][int]$Percent = -1)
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
 }
 [ComImport, Guid("5CDF2C82-841E-4546-9722-0CF74078229A"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
 interface Endpoint {
  void Register(); void Unregister(); void Count(); void SetDb();
  void SetMasterVolumeLevelScalar(float value, IntPtr ctx);
  void GetDb(); void GetMasterVolumeLevelScalar(out float value);
 }
 public static class Mixer {
  public static int Level(int pct) {
    Device device; object raw; float scalar;
    ((Devices)new Enumerator()).GetDefaultAudioEndpoint(0,1,out device);
    Guid id=typeof(Endpoint).GUID;
    device.Activate(ref id,23,IntPtr.Zero,out raw);
    Endpoint volume=(Endpoint)raw;
    if(pct>=0)volume.SetMasterVolumeLevelScalar(pct/100f,IntPtr.Zero);
    volume.GetMasterVolumeLevelScalar(out scalar);
    return (int)Math.Round(scalar*100);
  }
 }
}
'@
[PreAudio.Mixer]::Level($Percent)
