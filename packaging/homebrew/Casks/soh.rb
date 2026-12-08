cask "soh" do
  version "0.4.0"
  sha256 "c73174a9863dd8408dcf167f3374a7fbccdd6d907fc840491d958538f8df0b14"

  url "https://github.com/elsoul/soh/releases/download/v#{version}/Soh-#{version}-arm64.pkg",
      verified: "github.com/elsoul/soh/"
  name "Soh"
  desc "Local-first, zero-network Japanese input method powered by an on-device LM"
  homepage "https://soh.elsoul.nl/"

  livecheck do
    url :url
    strategy :github_latest
  end

  depends_on arch: :arm64
  depends_on macos: ">= :monterey"

  pkg "Soh-#{version}-arm64.pkg"

  # Normal upgrades (`brew upgrade --cask soh`) run preinstall/postinstall in-place,
  # flushing and preserving ~/Library/Application Support/Soh personal learning.
  uninstall quit:    "com.elsoullabo.inputmethod.Soh",
            pkgutil: "com.elsoullabo.inputmethod.Soh"

  zap trash: [
    "~/Library/Application Support/Soh",
    "~/Library/Preferences/com.elsoullabo.inputmethod.Soh.plist",
  ]
end
