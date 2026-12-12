cask "soh" do
  version "0.7.1"
  sha256 "4ba15fe42712a24297b19ff7d8cc086cfbf1d553318a3586c4223664ddd2f625"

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
