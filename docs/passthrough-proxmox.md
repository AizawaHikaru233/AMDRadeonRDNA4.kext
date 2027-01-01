# Passing the card through to a macOS VM (Proxmox VE)

Run on one card so far: a **Radeon AI PRO R9700** (`1002:7551`) passed through to Sequoia 15.8.1 on Proxmox VE 9.2
(Linux 7.0.2-6-pve, QEMU 11.0, OVMF, OpenCore), Intel Core i9-12900K on Z690, the card in the CPU's Gen5 x16 slot.
With the steps below the whole bring-up runs (stage 7), WindowServer runs on the driver's accelerator and
`system_profiler` reports Metal 3.

A user reports the same from an **RX 9070 XT** (`1002:7550`) passed through to Tahoe 26.7 on Proxmox VE 9.3 (QEMU 11.1, Ryzen 9
5950X on X570), driver 0.6.0 ([issue 229](https://github.com/RX4Darwin/AMDRadeonRDNA4/issues/229)). What is marked *(issue 229)*
below comes from that report and was not repeated here.

`tools/vm/proxmox/rdna4-passthrough.sh` holds the host-side steps.

## VM configuration

```
hostpci0: 0000:03:00.0,x-vga=1     # the GPU function only, and no pcie=1 (see below)
vga: none
```

- **No `pcie=1`.** As a PCIe device on q35's root port, macOS stopped for good in `IOPCIConfigurator::configure()
  PCI configuration PCI0`, whatever the BAR size or `npci`. Attached as a conventional PCI device (its PCIe capability
  hidden from the guest), it boots. *(issue 229)* On that machine macOS did boot with `pcie=1`, but gave the card's BARs no
  address: the kext logs `BAR0 (VRAM) has no address from macOS`, and there is no Metal.
- **Small VRAM BAR.** With Resizable BAR on in the host firmware the card has a 32 GB BAR 0. Resize it to 256 MB before
  the VM starts (`smallbar`; the device must be unbound to resize). OpenCore: `ResizeAppleGpuBars` = `0`.
  *(issue 229)* Nothing larger worked: with 1 GiB or 16 GiB macOS panics with a divide error in
  `AppleVirtIOBlockStorageDevice::start`. The boot disk sits behind the same PCI bridge as the card and probably loses its
  own BAR. Neither `-global q35-pcihost.pci-hole64-size=64G` nor OVMF's `X-PciMmio64Mb` changed that.
- **A cold card.** The driver takes over a PSP sOS it finds running (it does not reset the card as amdgpu does), and
  vfio's function reset leaves it running. `coldreset` does a secondary bus reset under the card's own switch, then reads
  the PSP's registers and refuses to start the VM if the sOS still runs.
- **The host's amdgpu once before each start** (`amdgpucycle`, below).
- **The OpenCore disk on virtio, not `ide0`.** *(issue 229)* On `ide0` macOS's AHCI driver waited out two timeouts of 60 s at each boot.

## Stopping the VM

Shut macOS down from its menu and wait for `quiesce: complete system power off` on the serial console before `qm stop`; macOS does not
power the VM off by itself *(issue 229)*. A VM stopped hard within 120 s of its start looks to the driver like a boot that hung: every later
boot then leaves the accelerator off, so there is no Metal, until this is run once in the guest:

```bash
sudo sysctl debug.rdna4_accel=0
```

## The host freeze: a second VM start on a card the bus reset does not clean

Without `amdgpucycle` the **whole host froze** on the second VM start of every host boot, with nothing in the host's log
or pstore (the NMI watchdog never fired; only a hardware watchdog brought the host back). The first start after the host
booted always passed, the second always froze: 6 of 6 host boots. The guest's serial console placed it at the PMFW's
start (`psp: LOAD_IP_FW(SMU)`): on a good start the PSP reports it loaded within 0.3 s and `EnableAllSmuFeatures`
answers 0.7 s later; on the bad ones the load never reported back, or the features took 6 s, and within seconds every
display's HPD dropped at once, register reads came back `0xffffffff` and the card's switch ports left the bus. Some of
those boots logged `vfio-pci 0000:03:00.1: Unable to change power state from D0 to D0, device inaccessible` on the way.

A secondary bus reset does not reset all of the card: the SMU's mailbox registers (`MP1 C2PMSG_66/90`) keep the last
run's values through both vfio's reset and `coldreset`'s, though the PMFW itself no longer answers. The VM is stopped hard
here, so the guest never shuts the PMFW down. The host's amdgpu bound to such a card starts it cleanly (no reset of its
own, `SMU is initialized successfully`), and its unbind leaves the card in a state the guest's next PMFW start survives:
with `amdgpucycle` first, 8 VM starts in a row on one host boot, no freeze. The card is back on vfio-pci when the VM
starts (`smallbar` binds it), so it stays on vfio-pci for other VMs too. amdgpu needs `linux-firmware` (Proxmox's
`pve-firmware` has it) and takes about 4 s.

Ruled out on the way: the root port to card link speed (it runs at Gen1 after a reset; freezes came at Gen5 as well, with
the host raising it first) and host runtime PM of the card's functions and bridges (all kept in D0: still frozen).

## Hookscript

```python
#!/usr/bin/env python3
import subprocess, sys
GPU = '0000:03:00.0'
S = '/usr/local/sbin/rdna4-passthrough.sh'
if sys.argv[2:] == ['pre-start']:
    subprocess.run([S, 'amdgpucycle', GPU], check=False)
    subprocess.run([S, 'smallbar', GPU], check=True)
    subprocess.run([S, 'coldreset', GPU], check=True)
```

## Debugging a host freeze

- A hardware watchdog: point Proxmox's `watchdog-mux` at one with `WATCHDOG_MODULE=` in `/etc/default/pve-ha-manager`.
  On the Z690 board here the chipset's TCO timer is locked off by the firmware (`iTCO_wdt` loads, its counter never
  moves); the Super I/O's (Nuvoton NCT6796, `w83627hf_wdt`) resets the board.
- The guest's serial console off the host as it is written: `serial=3` in the boot-args and the VM's serial socket
  relayed over TCP to another machine. A file on the host loses the last lines.
- `kernel.hardlockup_panic=1`, `kernel.panic=10` and `efi_pstore` for freezes the kernel can still see (none of these was).
- netconsole needs netpoll on its interface: a Proxmox bridge with a firewall port (`fwpr*`) refuses it.
