/*
 * soh_win_guids.h — Fixed COM / Text Services Framework (TSF) GUIDs for Soh.
 *
 * Never change these GUIDs once released; Windows registers them in HKCR/TSF
 * profiles under LANGID 0x0411 (ja-JP).
 */
#ifndef SOH_WIN_GUIDS_H
#define SOH_WIN_GUIDS_H

#include <guiddef.h>

// {CFC74F58-1A45-440F-98A9-0026F1D0A428}
static const GUID CLSID_SohTextService = {
    0xcfc74f58, 0x1a45, 0x440f, {0x98, 0xa9, 0x00, 0x26, 0xf1, 0xd0, 0xa4, 0x28}
};

// {F23F4B35-CE4F-4461-881D-8E0FE0D2075F}
static const GUID GUID_SohProfile = {
    0xf23f4b35, 0xce4f, 0x4461, {0x88, 0x1d, 0x8e, 0x0f, 0xe0, 0xd2, 0x07, 0x5f}
};

// {2DB08836-EE51-4C5A-B368-778E2D60481E}
static const GUID GUID_SohDisplayAttrInput = {
    0x2db08836, 0xee51, 0x4c5a, {0xb3, 0x68, 0x77, 0x8e, 0x2d, 0x60, 0x48, 0x1e}
};

// {F9CCBB30-74B7-4AE8-B890-7C7CB801AEA3}
static const GUID GUID_SohDisplayAttrTargetConverted = {
    0xf9ccbb30, 0x74b7, 0x4ae8, {0xb8, 0x90, 0x7c, 0x7c, 0xb8, 0x01, 0xae, 0xa3}
};

// {162E81AF-E3C3-40CC-BE07-52D8CDF56DC4}
static const GUID GUID_SohDisplayAttrConverted = {
    0x162e81af, 0xe3c3, 0x40cc, {0xbe, 0x07, 0x52, 0xd8, 0xcd, 0xf5, 0x6d, 0xc4}
};

// {42A85E36-8C12-4998-B32E-C80685657072}
static const GUID GUID_SohLangBarItem = {
    0x42a85e36, 0x8c12, 0x4998, {0xb3, 0x2e, 0xc8, 0x06, 0x85, 0x65, 0x70, 0x72}
};

#define SOH_CLSID_TEXT_SERVICE_STR L"{CFC74F58-1A45-440F-98A9-0026F1D0A428}"
#define SOH_APP_ID_STR             L"ELSOULLABO.Soh"
#define SOH_LANGID_JAPANESE        0x0411u

#endif /* SOH_WIN_GUIDS_H */
