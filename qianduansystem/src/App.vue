<template>
  <el-container style="height: 100vh; background: #F9FAFB; overflow: hidden">
    <!-- 顶部导航栏 -->
    <el-header style="background: #1E40AF; color: white; display: flex; align-items: center; justify-content: space-between; padding: 0 24px; height: 64px !important; flex-shrink: 0">
      <div class="header-left">
        <span style="font-size: 18px; font-weight: 700; letter-spacing: 0.5px">基于多尺度特征提取的人群计数系统</span>
      </div>
      <div class="header-nav">
        <el-button text style="color: white; font-size: 15px" @click="activeMenu = 'count'">人群计数</el-button>
        <el-button text style="color: white; font-size: 15px" @click="activeMenu = 'history'">历史记录</el-button>
        <el-button text style="color: white; font-size: 15px" @click="activeMenu = 'data'">数据管理</el-button>
      </div>
      <div class="header-right">
        <el-avatar size="small" style="background: #fff; color: #1E40AF">蒲</el-avatar>
        <span style="margin-left: 8px">人工221-蒲靖</span>
      </div>
    </el-header>

    <el-container style="height: calc(100vh - 64px)">
      <el-main style="padding: 20px; overflow-y: auto; background: #F9FAFB">
        <!-- 人群计数主界面 -->
        <div v-show="activeMenu === 'count'" class="module-container">
          <!-- 文件上传与参数配置区 -->
          <el-row :gutter="20">
            <el-col :span="16">
              <el-card shadow="hover" class="card-box">
                <template #header>
                  <div class="card-title">
                    <el-icon><Upload /></el-icon>
                    <span>文件上传（图片/视频）</span>
                  </div>
                </template>

                <el-radio-group v-model="uploadMode" style="margin-bottom: 15px">
                  <el-radio label="image">图片上传</el-radio>
                  <el-radio label="video">视频上传</el-radio>
                </el-radio-group>

                <el-upload
                  drag
                  :auto-upload="false"
                  :on-change="handleFileChange"
                  :on-remove="handleFileRemove"
                  :before-upload="beforeFileUpload"
                  :limit="1"
                  :accept="uploadMode === 'image' ? '.jpg,.png,.jpeg,.bmp' : '.mp4,.avi,.mov,.mkv,.flv'"
                  class="file-uploader"
                >
                  <el-icon class="uploader-icon"><UploadFilled /></el-icon>
                  <div class="el-upload__text" style="font-size: 16px; margin: 10px 0">
                    拖拽{{ uploadMode === 'image' ? '图片' : '视频' }}文件至此，或<em style="color: #1E40AF">点击选择文件</em>
                  </div>
                  <div class="el-upload__tip" style="color: #6B7280; font-size: 13px">
                    {{ uploadMode === 'image' 
                      ? '支持格式：jpg/png/jpeg/bmp | 单文件最大50MB | 适配监控/无人机拍摄影像' 
                      : '支持格式：mp4/avi/mov/mkv/flv | 单文件最大200MB | 建议时长≤30分钟 | 系统将逐帧进行人群计数与密度图生成' 
                    }}
                  </div>
                </el-upload>

                <div v-if="fileInfo.name" style="margin-top: 20px">
                  <el-divider content-position="left">文件预览</el-divider>
                  <div class="file-preview">
                    <img v-if="uploadMode === 'image'" :src="fileUrl" alt="预览图" style="width: 100%; max-height: 300px; object-fit: contain; border-radius: 8px" />
                    <video
                      v-else
                      ref="videoRef"
                      :src="fileUrl"
                      controls
                      style="width: 100%; max-height: 300px; border-radius: 8px; background: #000"
                    ></video>
                  </div>
                  <el-descriptions :column="2" border size="small" style="margin-top: 15px">
                    <el-descriptions-item label="文件名称">{{ fileInfo.name }}</el-descriptions-item>
                    <el-descriptions-item label="文件格式">{{ fileInfo.format }}</el-descriptions-item>
                    <el-descriptions-item label="文件大小">{{ fileInfo.size }}</el-descriptions-item>
                    <el-descriptions-item label="上传时间">{{ fileInfo.uploadTime }}</el-descriptions-item>
                  </el-descriptions>
                </div>
              </el-card>
            </el-col>

            <el-col :span="8">
              <el-card shadow="hover" class="card-box" style="height: 100%">
                <template #header>
                  <div class="card-title">
                    <el-icon><Setting /></el-icon>
                    <span>推理参数配置</span>
                  </div>
                </template>

                <el-form label-width="140px" size="default">
                  <el-form-item label="视频抽帧频率">
                    <el-select v-model="inferConfig.frameRate" style="width: 100%" :disabled="uploadMode === 'image'">
                      <el-option label="每秒1帧" :value="30" />
                      <el-option label="每秒5帧" :value="6" />
                      <el-option label="每秒10帧" :value="3" />
                    </el-select>
                  </el-form-item>
                  <el-form-item label="人流预警阈值">
                    <el-input-number v-model="inferConfig.warnThreshold" :min="1" :max="10000" style="width: 100%" />
                  </el-form-item>
                </el-form>

                <div class="action-buttons" style="margin-top: 30px">
                  <el-button
                    type="primary"
                    size="large"
                    :loading="isInferring"
                    :disabled="!fileInfo.name"
                    style="width: 100%; margin-bottom: 10px"
                    @click="startInfer"
                  >
                    <el-icon><VideoPlay /></el-icon>
                    {{ isInferring ? '推理中...' : '开始人群计数推理' }}
                  </el-button>
                  <el-button
                    size="large"
                    :disabled="!isInferring"
                    style="width: 48%; margin-right: 4%"
                    @click="pauseInfer"
                  >
                    {{ isPaused ? '继续推理' : '暂停推理' }}
                  </el-button>
                  <el-button
                    size="large"
                    :disabled="!isInferring"
                    style="width: 48%"
                    @click="stopInfer"
                  >
                    终止推理
                  </el-button>
                </div>
              </el-card>
            </el-col>
          </el-row>

          <!-- 推理结果展示区 -->
          <el-card v-if="inferResult.show" shadow="hover" class="card-box" style="margin-top: 20px">
            <template #header>
              <div class="card-title">
                <el-icon><DataAnalysis /></el-icon>
                <span>人群计数推理结果</span>
                <!-- <el-button type="primary" link style="margin-left: auto" @click="exportResult">
                  <el-icon><Download /></el-icon>
                  导出结果与密度图
                </el-button> -->
              </div>
            </template>

            <!-- 核心计数指标 -->
            <el-row :gutter="20" style="margin-bottom: 20px">
              <el-col :span="6">
                <el-card class="stat-card" style="background: linear-gradient(135deg, #1E40AF 0%, #3B82F6 100%); color: white">
                  <div class="stat-content">
                    <p class="stat-label">当前帧人数统计</p>
                    <p class="stat-value">{{ inferResult.currentCount }}</p>
                  </div>
                </el-card>
              </el-col>
              <el-col :span="6">
                <el-card class="stat-card" style="background: linear-gradient(135deg, #047857 0%, #10B981 100%); color: white">
                  <div class="stat-content">
                    <p class="stat-label">视频累计最大人数</p>
                    <p class="stat-value">{{ inferResult.maxCount }}</p>
                  </div>
                </el-card>
              </el-col>
              <el-col :span="6">
                <el-card class="stat-card" style="background: linear-gradient(135deg, #B45309 0%, #F59E0B 100%); color: white">
                  <div class="stat-content">
                    <p class="stat-label">平均人数</p>
                    <p class="stat-value">{{ inferResult.avgCount }}</p>
                  </div>
                </el-card>
              </el-col>
              <el-col :span="6">
                <el-card class="stat-card" :class="isWarn ? 'warn-card' : 'normal-card'">
                  <div class="stat-content">
                    <p class="stat-label">预警状态</p>
                    <p class="stat-value">{{ isWarn ? '人流超限预警' : '正常' }}</p>
                  </div>
                </el-card>
              </el-col>
            </el-row>

            <!-- 原图与密度图对比（固定双列显示） -->
            <el-row :gutter="20">
              <el-col :span="12">
                <h4 style="margin-bottom: 10px">原图/视频帧</h4>
                <div class="img-container">
                  <img v-if="uploadMode === 'image'" :src="fileUrl" alt="原图" style="width: 100%; border-radius: 8px" />
                  <video
                    v-else
                    ref="playVideoRef"
                    :src="inferResult.originalVideoUrl"
                    style="width: 100%; border-radius: 8px; background: #000"
                    controls
                    @play="syncVideos('play')"
                    @pause="syncVideos('pause')"
                    @timeupdate="syncVideos('time')"
                    @seeked="syncVideos('seek')"
                  ></video>
                </div>
              </el-col>

              <el-col :span="12">
                <h4 style="margin-bottom: 10px">人群密度热力图</h4>
                <div class="density-map-container">
                  <img 
                    v-if="uploadMode === 'image' && inferResult.heatmap" 
                    :src="'data:image/jpeg;base64,' + inferResult.heatmap" 
                    style="width:100%; border-radius:8px;" 
                  />
                  <video
                    v-else-if="uploadMode === 'video'"
                    ref="densityVideoRef"
                    :src="inferResult.densityVideoUrl"
                    style="width: 100%; border-radius: 8px; background: #000"
                    muted
                    playsinline
                    preload="auto"
                    controls
                    @canplay="onDensityVideoReady"
                  ></video>
                  <div v-else style="width: 100%; height: 300px; display:flex; align-items:center; justify-content:center; color:#999;">
                    等待推理结果...
                  </div>
                </div>
              </el-col>
            </el-row>

            <!-- 人数变化曲线 -->
            <div v-if="uploadMode === 'video'" style="margin-top: 20px">
              <h4 style="margin-bottom: 10px">视频帧人数变化曲线</h4>
              <div id="countLineChart" style="width: 100%; height: 250px"></div>
            </div>

            <el-alert
              v-if="isWarn"
              title="人流超限预警"
              :description="`当前检测人数${inferResult.currentCount}人，超过预设预警阈值${inferConfig.warnThreshold}人，请注意人员聚集风险！`"
              type="warning"
              show-icon
              style="margin-top: 20px"
            />
          </el-card>
        </div>

        <!-- 历史记录模块 -->
        <div v-show="activeMenu === 'history'" class="module-container">
          <el-card shadow="hover" title="推理历史记录">
            <el-table :data="historyList" border style="width: 100%">
              <el-table-column prop="time" label="推理时间" width="180" />
              <el-table-column prop="fileName" label="文件名称" />
              <el-table-column prop="fileType" label="文件类型" width="100" />
              <el-table-column prop="maxCount" label="峰值人数" width="100" />
              <el-table-column prop="warnStatus" label="预警状态" width="100">
                <template #default="scope">
                  <el-tag :type="scope.row.warnStatus === '正常' ? 'success' : 'warning'">{{ scope.row.warnStatus }}</el-tag>
                </template>
              </el-table-column>
              <!-- <el-table-column label="操作" width="200">
                <template #default>
                  <el-button type="text">查看详情</el-button>
                  <el-button type="text">导出报告</el-button>
                  <el-button type="text" danger>删除</el-button>
                </template>
              </el-table-column> -->
            </el-table>
          </el-card>
        </div>

        <!-- 数据集管理模块 -->
        <div v-show="activeMenu === 'data'" class="module-container">
          <el-card shadow="hover" title="数据集管理">
            <el-row :gutter="20">
              <el-col :span="8">
                <el-card class="dataset-card">
                  <h4>ShanghaiTech数据集</h4>
                  <p>样本数：1198张</p>
                  <p>标注方式：人头点标注</p>
                  <el-button type="primary" link>加载数据集</el-button>
                </el-card>
              </el-col>
              <el-col :span="8">
                <el-card class="dataset-card">
                  <h4>UCF-QNRF数据集</h4>
                  <p>样本数：1535张</p>
                  <p>标注方式：人头点标注</p>
                  <el-button type="primary" link>加载数据集</el-button>
                </el-card>
              </el-col>
              <el-col :span="8">
                <el-card class="dataset-card">
                  <h4>DroneCrowd无人机数据集</h4>
                  <p>样本数：3380张</p>
                  <p>标注方式：人头框标注</p>
                  <el-button type="primary" link>加载数据集</el-button>
                </el-card>
              </el-col>
            </el-row>
          </el-card>
        </div>

        <!-- 模型管理模块 -->
      </el-main>
    </el-container>

    <el-footer style="height: 36px !important; line-height: 36px; text-align: center; background: white; border-top: 1px solid #E5E7EB; font-size: 12px; color: #6B7280; flex-shrink: 0">
      系统状态：{{ systemStatus }} | 当前模型版本：V1.0 | 大连民族大学 计算机科学与工程学院 人工智能专业 毕业设计 © 2026
    </el-footer>
  </el-container>
</template>

<script setup>
import { ref, onMounted, nextTick, onUnmounted } from 'vue'
import { ElMessage, ElMessageBox } from 'element-plus'
import * as echarts from 'echarts'
import axios from 'axios'

// 全局配置
const API_BASE_URL = 'http://localhost:8000'
const activeMenu = ref('count')
const systemStatus = ref('系统正常运行')
const uploadMode = ref('image')
const isInferring = ref(false)
const isPaused = ref(false)

// 视频Ref
const videoRef = ref(null)
const playVideoRef = ref(null)
const densityVideoRef = ref(null)

// 文件状态
const fileInfo = ref({
  name: '',
  format: '',
  size: '',
  uploadTime: '',
  raw: null
})
const fileUrl = ref('')

// 推理配置（固定无用参数为最优默认值）
const inferConfig = ref({
  frameRate: 5,
  warnThreshold: 100
})

// 推理结果（完整字段，避免重置丢失）
const inferResult = ref({
  show: false,
  currentCount: 0,
  maxCount: 0,
  avgCount: 0,
  countList: [],
  heatmap: '',
  originalVideoUrl: '',
  densityVideoUrl: ''
})

// 预警状态
const isWarn = ref(false)

// 历史记录
const historyList = ref([

])

// ECharts实例
let countLineChart = null
let metricChart = null
let speedChart = null
let inferTimer = null

// ===================== 视频同步与监听函数 =====================
const syncVideos = (type) => {
  if (!playVideoRef.value || !densityVideoRef.value) return
  
  const leftVid = playVideoRef.value
  const rightVid = densityVideoRef.value

  if (rightVid.readyState < 2) return

  if (type === 'play') {
    rightVid.play().catch(err => {
      console.error("密度图视频播放失败", err)
      ElMessage.error("密度图视频播放失败，请检查控制台报错")
    })
  } else if (type === 'pause') {
    rightVid.pause()
  } else if (type === 'time' || type === 'seek') {
    if (Math.abs(rightVid.currentTime - leftVid.currentTime) > 0.1) {
      rightVid.currentTime = leftVid.currentTime
    }
  }
}

const onDensityVideoReady = () => {
  console.log("✅ 密度图视频加载完成，地址：", inferResult.value.densityVideoUrl)
  if (playVideoRef.value && !playVideoRef.value.paused) {
    densityVideoRef.value.play().catch(err => console.error("密度图播放失败", err))
  }
}

// ===================== 文件上传处理 =====================
const beforeFileUpload = (file) => {
  const maxSize = uploadMode.value === 'image' ? 50 * 1024 * 1024 : 200 * 1024 * 1024
  const imageTypes = ['image/jpeg', 'image/png', 'image/bmp']
  const videoTypes = ['video/mp4', 'video/avi', 'video/quicktime', 'video/x-matroska', 'video/x-flv']

  const isValidType = uploadMode.value === 'image' 
    ? imageTypes.includes(file.type) 
    : videoTypes.includes(file.type)

  if (!isValidType) {
    ElMessage.error(`不支持的文件格式，请上传${uploadMode.value === 'image' ? '图片' : '视频'}文件！`)
    return false
  }
  if (file.size > maxSize) {
    ElMessage.error(`文件大小不能超过${uploadMode.value === 'image' ? '50MB' : '200MB'}！`)
    return false
  }
  return true
}

const handleFileChange = (file) => {
  const rawFile = file.raw
  resetInfer()
  fileInfo.value = {
    name: rawFile.name,
    format: rawFile.name.split('.').pop().toUpperCase(),
    size: (rawFile.size / 1024 / 1024).toFixed(2) + 'MB',
    uploadTime: new Date().toLocaleString('zh-CN'),
    raw: rawFile
  }
  fileUrl.value = URL.createObjectURL(rawFile)
  ElMessage.success('文件上传成功！请配置推理参数后开始计数')
}

const handleFileRemove = () => {
  resetInfer()
  fileInfo.value = { name: '', format: '', size: '', uploadTime: '', raw: null }
  if (fileUrl.value) {
    URL.revokeObjectURL(fileUrl.value)
    fileUrl.value = ''
  }
}

// ===================== 推理核心函数 =====================
const startInfer = async () => {
  if (!fileInfo.value.raw) {
    ElMessage.warning('请先上传文件！')
    return
  }
  
  isInferring.value = true
  systemStatus.value = '正在连接后端推理...'
  inferResult.value.show = true

  const formData = new FormData()
  // 仅传递需要的参数
  formData.append('file', fileInfo.value.raw)
  if (uploadMode.value === 'video') {
    formData.append('frame_skip', inferConfig.value.frameRate)
  }

  try {
    let response

    if (uploadMode.value === 'image') {
      systemStatus.value = '正在分析图片...'
      response = await axios.post(`${API_BASE_URL}/predict/image`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' }
      })

      inferResult.value = {
        show: true,
        currentCount: response.data.count,
        maxCount: response.data.count,
        avgCount: response.data.count,
        countList: [response.data.count],
        heatmap: response.data.heatmap,
        originalVideoUrl: '',
        densityVideoUrl: ''
      }
      
      isWarn.value = response.data.count >= inferConfig.value.warnThreshold

    } else {
      systemStatus.value = '正在分析视频 (生成中)...'
      response = await axios.post(`${API_BASE_URL}/predict/video`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
        timeout: 180000
      })

      const counts = response.data.counts
      console.log("✅ 后端返回结果", response.data)
      
      const originalVideoUrl = response.data.original_video_url
      const densityVideoUrl = response.data.density_video_url

      inferResult.value = {
        show: true,
        currentCount: counts[counts.length - 1],
        maxCount: response.data.max_count,
        avgCount: response.data.avg_count,
        countList: counts,
        heatmap: '',
        originalVideoUrl: originalVideoUrl,
        densityVideoUrl: densityVideoUrl
      }

      console.log("📌 原视频地址", originalVideoUrl)
      console.log("📌 密度图视频地址", densityVideoUrl)

      isWarn.value = response.data.max_count >= inferConfig.value.warnThreshold

      nextTick(() => {
        initCountLineChart()
        updateCountLineChart(counts)
      })
    }

    historyList.value.unshift({
      time: new Date().toLocaleString('zh-CN'),
      fileName: fileInfo.value.name,
      fileType: uploadMode.value === 'image' ? '图片' : '视频',
      maxCount: inferResult.value.maxCount,
      warnStatus: isWarn.value ? '人流超限' : '正常'
    })

    systemStatus.value = '推理完成'
    ElMessage.success('人群计数推理完成！')

  } catch (error) {
    console.error("❌ 推理失败", error)
    ElMessage.error('推理失败: ' + (error.response?.data?.message || error.message))
    systemStatus.value = '推理异常'
  } finally {
    isInferring.value = false
  }
}

const pauseInfer = () => {
  isPaused.value = !isPaused.value
  if (isPaused.value) {
    playVideoRef.value?.pause()
    systemStatus.value = '推理已暂停'
  } else {
    playVideoRef.value?.play()
    systemStatus.value = '人群计数推理中'
  }
}

const stopInfer = () => {
  ElMessageBox.confirm('确定要终止当前推理吗？', '提示', {
    confirmButtonText: '确定',
    cancelButtonText: '取消',
    type: 'warning'
  }).then(() => {
    clearInterval(inferTimer)
    isInferring.value = false
    isPaused.value = false
    systemStatus.value = '推理已终止'
    playVideoRef.value?.pause()
    ElMessage.info('推理已终止')
  }).catch(() => {})
}

// 重置推理结果
const resetInfer = () => {
  clearInterval(inferTimer)
  isInferring.value = false
  isPaused.value = false
  inferResult.value = {
    show: false,
    currentCount: 0,
    maxCount: 0,
    avgCount: 0,
    countList: [],
    heatmap: '',
    originalVideoUrl: '',
    densityVideoUrl: ''
  }
  isWarn.value = false
  systemStatus.value = '系统正常运行'
}

// const exportResult = () => {
//   ElMessage.success('正在导出计数结果与密度图...')
// }

// ===================== ECharts图表函数 =====================
const initCountLineChart = () => {
  if (countLineChart) countLineChart.dispose()
  const chartDom = document.getElementById('countLineChart')
  countLineChart = echarts.init(chartDom)
  const option = {
    tooltip: { trigger: 'axis' },
    grid: { left: '3%', right: '4%', bottom: '3%', containLabel: true },
    xAxis: { type: 'category', boundaryGap: false, data: [] },
    yAxis: { type: 'value', name: '人数' },
    series: [
      {
        name: '统计人数',
        type: 'line',
        smooth: true,
        data: [],
        areaStyle: {
          color: new echarts.graphic.LinearGradient(0, 0, 0, 1, [
            { offset: 0, color: 'rgba(30, 64, 175, 0.3)' },
            { offset: 1, color: 'rgba(30, 64, 175, 0.05)' }
          ])
        },
        lineStyle: { color: '#1E40AF', width: 2 },
        itemStyle: { color: '#1E40AF' }
      },
      {
        name: '预警阈值',
        type: 'line',
        markLine: {
          silent: true,
          data: [{ yAxis: inferConfig.value.warnThreshold, name: '预警线' }],
          lineStyle: { color: '#F59E0B', type: 'dashed' },
          label: { formatter: '预警阈值' }
        }
      }
    ]
  }
  countLineChart.setOption(option)
}

const updateCountLineChart = (countList) => {
  const xData = countList.map((_, index) => `第${index+1}帧`)
  countLineChart.setOption({
    xAxis: { data: xData },
    series: [{ data: countList }]
  })
}

const initMetricChart = () => {
  metricChart = echarts.init(document.getElementById('metricChart'))
  const option = {
    tooltip: { trigger: 'axis' },
    legend: { data: ['MAE', 'MSE'], top: '5%' },
    grid: { left: '3%', right: '4%', bottom: '3%', containLabel: true },
    xAxis: { type: 'category', data: ['第1轮', '第2轮', '第3轮', '第4轮', '第5轮', '第6轮', '第7轮'] },
    yAxis: { type: 'value' },
    series: [
      { name: 'MAE', type: 'line', data: [128, 96, 75, 62, 55, 49, 46], smooth: true, color: '#1E40AF' },
      { name: 'MSE', type: 'line', data: [256, 189, 142, 110, 95, 82, 76], smooth: true, color: '#F59E0B' }
    ]
  }
  metricChart.setOption(option)
}

const initSpeedChart = () => {
  speedChart = echarts.init(document.getElementById('speedChart'))
  const option = {
    tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } },
    grid: { left: '3%', right: '4%', bottom: '3%', containLabel: true },
    xAxis: { type: 'category', data: ['1080P图片', '720P图片', '480P图片', '视频(1fps)', '视频(5fps)', '视频(10fps)'] },
    yAxis: { type: 'value', name: '推理耗时(ms)' },
    series: [
      {
        name: '推理耗时',
        type: 'bar',
        data: [45, 32, 18, 42, 185, 360],
        itemStyle: { color: '#10B981' },
        barWidth: '40%'
      }
    ]
  }
  speedChart.setOption(option)
}

// ===================== 生命周期 =====================
onMounted(() => {
  window.addEventListener('resize', () => {
    countLineChart?.resize()
    metricChart?.resize()
    speedChart?.resize()
  })
  nextTick(() => {
    initMetricChart()
    initSpeedChart()
  })
})

onUnmounted(() => {
  clearInterval(inferTimer)
  countLineChart?.dispose()
  metricChart?.dispose()
  speedChart?.dispose()
  if (fileUrl.value) {
    URL.revokeObjectURL(fileUrl.value)
  }
})
</script>

<style scoped>
.module-container {
  width: 100%;
}

.card-box {
  width: 100%;
}

.card-title {
  display: flex;
  align-items: center;
  gap: 8px;
  font-weight: 600;
  font-size: 16px;
  color: #111827;
}

.file-uploader {
  width: 100%;
}

.file-uploader :deep(.el-upload-dragger) {
  width: 100%;
  height: 160px;
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: center;
}

.uploader-icon {
  font-size: 48px;
  color: #1E40AF;
}

.file-preview {
  display: flex;
  justify-content: center;
  align-items: center;
  width: 100%;
}

.action-buttons {
  display: flex;
  flex-wrap: wrap;
}

.stat-card {
  height: 100px;
  display: flex;
  align-items: center;
  padding: 0 20px;
}

.stat-content {
  width: 100%;
}

.stat-label {
  font-size: 14px;
  margin: 0 0 8px 0;
  opacity: 0.9;
}

.stat-value {
  font-size: 28px;
  font-weight: 700;
  margin: 0;
  line-height: 1;
}

.normal-card {
  background: linear-gradient(135deg, #6B7280 0%, #9CA3AF 100%);
  color: white;
  height: 100px;
  display: flex;
  align-items: center;
  padding: 0 20px;
}

.warn-card {
  background: linear-gradient(135deg, #B91C1C 0%, #EF4444 100%);
  color: white;
  height: 100px;
  display: flex;
  align-items: center;
  padding: 0 20px;
}

.img-container, .density-map-container {
  width: 100%;
  min-height: 300px;
  border-radius: 8px;
  overflow: hidden;
  background: #F3F4F6;
}

.dataset-card {
  text-align: center;
  height: 150px;
  display: flex;
  flex-direction: column;
  justify-content: center;
}

.dataset-card h4 {
  margin: 0 0 10px 0;
  font-weight: 600;
}

.dataset-card p {
  margin: 5px 0;
  color: #6B7280;
  font-size: 14px;
}

:deep(.el-card__header) {
  padding: 16px 20px;
  background: #F9FAFB;
  border-bottom: 1px solid #F3F4F6;
}

:deep(.el-main) {
  box-sizing: border-box;
}
</style>