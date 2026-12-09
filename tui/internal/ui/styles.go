package ui

import (
	"fmt"

	"github.com/charmbracelet/lipgloss"
)

// Palette tokens: dark slate / indigo / emerald theme.
var (
	ColorBg         = lipgloss.Color("#0F172A")
	ColorSurface    = lipgloss.Color("#1E293B")
	ColorSurfaceAlt = lipgloss.Color("#162032")
	ColorBorder     = lipgloss.Color("#334155")
	ColorIndigo     = lipgloss.Color("#6366F1")
	ColorIndigoSoft = lipgloss.Color("#818CF8")
	ColorEmerald    = lipgloss.Color("#34D399")
	ColorEmeraldDim = lipgloss.Color("#059669")
	ColorAmber      = lipgloss.Color("#FBBF24")
	ColorRose       = lipgloss.Color("#FB7185")
	ColorText       = lipgloss.Color("#F8FAFC")
	ColorSubtle     = lipgloss.Color("#CBD5E1")
	ColorMuted      = lipgloss.Color("#94A3B8")
	ColorDim        = lipgloss.Color("#64748B")
)

// Styles holds shared lipgloss styles for the TUI.
type Styles struct {
	HeaderBar       lipgloss.Style
	Brand           lipgloss.Style
	ProfilePill     lipgloss.Style
	ThinkOnBadge    lipgloss.Style
	ThinkOffBadge   lipgloss.Style
	HeaderMetric    lipgloss.Style
	HeaderDivider   lipgloss.Style
	UserLabel       lipgloss.Style
	UserBlock       lipgloss.Style
	AssistantLabel  lipgloss.Style
	AssistantBlock  lipgloss.Style
	ThinkHeader     lipgloss.Style
	ThinkBody       lipgloss.Style
	SystemCard      lipgloss.Style
	SystemTitle     lipgloss.Style
	ErrorCard       lipgloss.Style
	ErrorText       lipgloss.Style
	ComposerBox     lipgloss.Style
	ComposerBusyBox lipgloss.Style
	FooterHelp      lipgloss.Style
	LauncherCard    lipgloss.Style
	LauncherActive  lipgloss.Style
	InstalledBadge  lipgloss.Style
	MissingBadge    lipgloss.Style
	Muted           lipgloss.Style
	KeyHint         lipgloss.Style
}

// DefaultStyles builds the dark slate/indigo/emerald theme styles.
func DefaultStyles() Styles {
	return Styles{
		HeaderBar: lipgloss.NewStyle().
			Background(ColorSurface).
			Foreground(ColorText).
			Padding(0, 1),
		Brand: lipgloss.NewStyle().
			Bold(true).
			Foreground(ColorIndigoSoft),
		ProfilePill: lipgloss.NewStyle().
			Bold(true).
			Foreground(ColorText).
			Background(ColorIndigo).
			Padding(0, 1),
		ThinkOnBadge: lipgloss.NewStyle().
			Bold(true).
			Foreground(ColorEmerald),
		ThinkOffBadge: lipgloss.NewStyle().
			Foreground(ColorDim),
		HeaderMetric: lipgloss.NewStyle().
			Foreground(ColorSubtle),
		HeaderDivider: lipgloss.NewStyle().
			Foreground(ColorBorder),
		UserLabel: lipgloss.NewStyle().
			Bold(true).
			Foreground(ColorIndigoSoft),
		UserBlock: lipgloss.NewStyle().
			Border(lipgloss.ThickBorder(), false, false, false, true).
			BorderForeground(ColorIndigo).
			PaddingLeft(1).
			Foreground(ColorText),
		AssistantLabel: lipgloss.NewStyle().
			Bold(true).
			Foreground(ColorEmerald),
		AssistantBlock: lipgloss.NewStyle().
			Border(lipgloss.ThickBorder(), false, false, false, true).
			BorderForeground(ColorEmeraldDim).
			PaddingLeft(1).
			Foreground(ColorText),
		ThinkHeader: lipgloss.NewStyle().
			Italic(true).
			Foreground(ColorMuted),
		ThinkBody: lipgloss.NewStyle().
			Italic(true).
			Foreground(ColorDim).
			Border(lipgloss.NormalBorder(), false, false, false, true).
			BorderForeground(ColorBorder).
			PaddingLeft(1),
		SystemCard: lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(ColorBorder).
			Background(ColorSurfaceAlt).
			Foreground(ColorSubtle).
			Padding(0, 1),
		SystemTitle: lipgloss.NewStyle().
			Bold(true).
			Foreground(ColorIndigoSoft),
		ErrorCard: lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(ColorRose).
			Foreground(ColorRose).
			Padding(0, 1),
		ErrorText: lipgloss.NewStyle().
			Foreground(ColorRose),
		ComposerBox: lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(ColorIndigo).
			Padding(0, 1),
		ComposerBusyBox: lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(ColorBorder).
			Padding(0, 1),
		FooterHelp: lipgloss.NewStyle().
			Foreground(ColorMuted).
			Padding(0, 1),
		LauncherCard: lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(ColorBorder).
			Padding(0, 1),
		LauncherActive: lipgloss.NewStyle().
			Border(lipgloss.RoundedBorder()).
			BorderForeground(ColorIndigo).
			Background(ColorSurfaceAlt).
			Padding(0, 1),
		InstalledBadge: lipgloss.NewStyle().
			Bold(true).
			Foreground(ColorEmerald),
		MissingBadge: lipgloss.NewStyle().
			Foreground(ColorAmber),
		Muted: lipgloss.NewStyle().
			Foreground(ColorMuted),
		KeyHint: lipgloss.NewStyle().
			Bold(true).
			Foreground(ColorSubtle),
	}
}

// GPUTempStyle returns emerald (<70C), amber (70-77C), or rose (>=78C).
func GPUTempStyle(tempC int) lipgloss.Style {
	switch {
	case tempC <= 0:
		return lipgloss.NewStyle().Foreground(ColorDim)
	case tempC < 70:
		return lipgloss.NewStyle().Bold(true).Foreground(ColorEmerald)
	case tempC < 78:
		return lipgloss.NewStyle().Bold(true).Foreground(ColorAmber)
	default:
		return lipgloss.NewStyle().Bold(true).Foreground(ColorRose)
	}
}

// FormatBytesGB formats byte counts as decimal GB (e.g. "24.2 GB").
func FormatBytesGB(bytes int64) string {
	if bytes <= 0 {
		return "0.0 GB"
	}
	return fmt.Sprintf("%.1f GB", float64(bytes)/1e9)
}
