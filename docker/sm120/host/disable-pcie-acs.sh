#!/usr/bin/env bash
# Disable PCIe ACS on all PCI bridges/switches so GPU-to-GPU P2P over Broadcom PEX890xx
# Gen 5 switches works directly without root-complex redirection.
set -euo pipefail
count=0
for bdf in $(lspci -d ::0604 | awk '{print $1}'); do
  acs=$(setpci -s "$bdf" ECAP_ACS+0x6.w 2>/dev/null || true)
  if [[ -n "$acs" && "$acs" != "0000" ]]; then
    setpci -s "$bdf" ECAP_ACS+0x6.w=0000
    count=$((count + 1))
  fi
done
echo "disable-pcie-acs: cleared ACS on ${count} PCIe bridges"
