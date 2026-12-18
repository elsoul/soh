cask "soh" do
  version "0.8.3"
  sha256 "019d0e50ec941e391a5191185ab7b57f614ae752b951292028ffcf9eb36f8df3"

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
