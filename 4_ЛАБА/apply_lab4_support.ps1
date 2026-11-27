$ErrorActionPreference = "Stop"

$graphics = ".\source\graphics_internal.cpp"
$cmake = ".\CMakeLists.txt"

if (-not (Test-Path $graphics)) {
    throw "source\graphics_internal.cpp not found"
}

if (-not (Test-Path $cmake)) {
    throw "CMakeLists.txt not found"
}

Copy-Item $graphics "$graphics.lab4-backup" -Force
Copy-Item $cmake "$cmake.lab4-backup" -Force

$g = Get-Content $graphics -Raw

# Dynamic Rendering is core Vulkan 1.3.
$g = $g -replace `
    'require_api_version\(VK_MAKE_VERSION\(1,\s*1,\s*0\)\)', `
    'require_api_version(VK_MAKE_VERSION(1, 3, 0))'

if ($g -notmatch 'dynamicRendering\s*=\s*VK_TRUE') {
    $featureBlock = @'
	VkPhysicalDeviceVulkan13Features required_features_13{};
	required_features_13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
	required_features_13.dynamicRendering = VK_TRUE;

'@

    $g = $g -replace `
        '(\s*vkb::PhysicalDeviceSelector pds\(vkb_instance,\s*vk_surface\);)', `
        ($featureBlock + '$1')

    $g = $g -replace `
        'auto pds_result = pds\.prefer_gpu_device_type', `
        "auto pds_result = pds.set_minimum_version(1, 3)`r`n`t`t`t`t`t`t .set_required_features_13(required_features_13)`r`n`t`t`t`t`t`t .prefer_gpu_device_type"
}

Set-Content $graphics $g -Encoding UTF8

$c = Get-Content $cmake -Raw

if ($c -notmatch 'compile_shader\(shadow\.vert\)') {
    if ($c -match 'compile_shader\(cone\.frag\)') {
        $c = $c -replace `
            '(compile_shader\(cone\.frag\))', `
            "`$1`r`n`tcompile_shader(shadow.vert)"
    }
    else {
        $c = $c -replace `
            '(\s*add_custom_target\(shaders DEPENDS)', `
            "`r`n`tcompile_shader(cone.vert)`r`n`tcompile_shader(cone.frag)`r`n`tcompile_shader(shadow.vert)`r`n`r`n`$1"
    }
}

Set-Content $cmake $c -Encoding UTF8

Write-Host "Lab 4 support patch applied."
Write-Host "Vulkan 1.3 + dynamicRendering enabled."
Write-Host "shadow.vert added to CMake shader compilation."
