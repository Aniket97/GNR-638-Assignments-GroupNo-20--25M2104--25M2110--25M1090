
#include <algorithm>
#include <sstream>
#include <future>
#include <mutex>
#include <thread>
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <cmath>
#include <utility>
#include <cstdint>

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>


namespace py = pybind11;

using namespace std;

// source referred: https://www.geeksforgeeks.org/machine-learning/ml-neural-network-implementation-in-c-from-scratch/
// https://projectai.in/projects/8bc71c55-d202-4b03-bca6-49a706da18f0/tasks/4033a68e-9142-4746-9c6a-7449876e9855?tab=task
vector<float> denseForward(
    const vector<float>& input,
    const vector<vector<float>>& weights,
    const vector<float>& bias
) {
    // weights is in the form of in_dim * out_dim
    int in_dim = input.size();
    int out_dim = bias.size();

    vector<float> output(out_dim, 0.0f);

    for (int j = 0; j < out_dim; j++) {
        float sum = bias[j];

        for (int i = 0; i < in_dim; i++) {
            sum += input[i] * weights[i][j];
        }

        output[j] = sum;
    }

    return output;
}

void denseBackward(
    const vector<float>& input,
    const vector<vector<float>>& weights,
    const vector<float>& dout,
    vector<float>& dx,
    vector<vector<float>>& dW,
    vector<float>& db
) {
    int in_dim = input.size();
    int out_dim = dout.size();
    
    dx.assign(in_dim, 0.0f);
    dW.assign(in_dim, vector<float>(out_dim, 0.0f));
    db.assign(out_dim, 0.0f);

    for (int j = 0; j < out_dim; j++) {
        db[j] += dout[j];
    }

    for (int i = 0; i < in_dim; i++) {
        for (int j = 0; j < out_dim; j++) {
            dW[i][j] += input[i] * dout[j];
        }
    }

    for (int i = 0; i < in_dim; i++) {
        for (int j = 0; j < out_dim; j++) {
            dx[i] += weights[i][j] * dout[j];
        }
    }
}

vector<vector<vector<vector<float>>>> maxPool2D_batch(
    const vector<vector<vector<vector<float>>>>& input,
    const int pool_h,
    const int pool_w,
    const int stride
) {
    int batch = input.size();
    int C = input[0].size();
    int H = input[0][0].size();
    int W = input[0][0][0].size();

    // using the formula: output_size = (input_size - pool_size) / stride + 1 
    // source: https://www.geeksforgeeks.org/deep-learning/cnn-introduction-to-pooling-layer/
    int out_h = ( (H - pool_h) / stride ) + 1;
    int out_w = ( (W - pool_w) / stride ) + 1;
    
    vector<vector<vector<vector<float>>>> output(
        batch, vector<vector<vector<float>>>(C, vector<vector<float>>(out_h, vector<float>(out_w, 0.0f)))
    );

    vector<future<vector<vector<vector<float>>>>> futures;
    futures.reserve(batch);

    for (int b = 0; b < batch; b++) {
        futures.push_back(std::async(std::launch::async, [&input, pool_h, pool_w, stride](int idx) {
            int C_loc = input[idx].size();
            int H_loc = input[idx][0].size();
            int W_loc = input[idx][0][0].size();
            int out_h_loc = ((H_loc - pool_h) / stride) + 1;
            int out_w_loc = ((W_loc - pool_w) / stride) + 1;

            vector<vector<vector<float>>> out(C_loc, vector<vector<float>>(out_h_loc, vector<float>(out_w_loc, 0.0f)));

            for (int c = 0; c < C_loc; c++) {
                for (int i = 0; i < out_h_loc; i++) {
                    for (int j = 0; j < out_w_loc; j++) {
                        float max_val = -1e9f;
                        for (int ph = 0; ph < pool_h; ph++) {
                            for (int pw = 0; pw < pool_w; pw++) {
                                int h = i * stride + ph;
                                int w = j * stride + pw;
                                max_val = max(max_val, input[idx][c][h][w]);
                            }
                        }
                        out[c][i][j] = max_val;
                    }
                }
            }

            return out;
        }, b));
    }

    for (int b = 0; b < batch; b++) {
        output[b] = futures[b].get();
    }

    return output;
}

vector<vector<vector<float>>> maxPool2D(
    const vector<vector<vector<float>>>& input,
    const int pool_h,
    const int pool_w,
    const int stride
) {
    int C = input.size();
    int H = input[0].size();
    int W = input[0][0].size();

    // using the formula: output_size = (input_size - pool_size) / stride + 1 
    // source: https://www.geeksforgeeks.org/deep-learning/cnn-introduction-to-pooling-layer/
    int out_h = ( (H - pool_h) / stride ) + 1;
    int out_w = ( (W - pool_w) / stride ) + 1;
    
    vector<vector<vector<float>>> output(
        C, vector<vector<float>>(out_h, vector<float>(out_w, 0.0f))
    );

    for (int c = 0; c < C; c++) {
        for (int i = 0; i < out_h; i++) {
            for (int j = 0; j < out_w; j++) {
                float max_val = -1e9f;
                for (int ph = 0; ph < pool_h; ph++) {
                    for (int pw = 0; pw < pool_w; pw++) {
                        int h = i * stride + ph;
                        int w = j * stride + pw;
                        max_val = max(max_val, input[c][h][w]);
                    }
                }
                output[c][i][j] = max_val;
            }
        }
    }

    return output;
}

vector<vector<vector<float>>> maxPool2DBackward(
    const vector<vector<vector<float>>>& input,
    const vector<vector<vector<float>>>& dout,
    const int pool_h,
    const int pool_w,
    const int stride
) {
    // so maxpool backward just needs which input value was the max for each output position, 
    // so that it can route the gradient
    int C = input.size();
    int H = input[0].size();
    int W = input[0][0].size();

    int out_h = dout[0].size();
    int out_w = dout[0][0].size();
    
    vector<vector<vector<float>>> dinput(
        C, vector<vector<float>>(H, vector<float>(W, 0.0f))
    );

    for (int c = 0; c < C; c++) {
        for (int i = 0; i < out_h; i++) {
            for (int j = 0; j < out_w; j++) {
                float max_val = -1e9f;
                int max_h = -1;
                int max_w = -1;
                for (int ph = 0; ph < pool_h; ph++) {
                    for (int pw = 0; pw < pool_w; pw++) {
                        int h = i * stride + ph;
                        int w = j * stride + pw;
                        if (input[c][h][w] > max_val) {
                            max_val = input[c][h][w];
                            max_h = h;
                            max_w = w;
                        }
                    }
                }
                dinput[c][max_h][max_w] += dout[c][i][j];
            }
        }
    }

    return dinput;
}

vector<float> reluVectorForward(const vector<float>& input)
{
    int n = input.size();
    vector<float> output(n, 0.0f);

    for (int i = 0; i < n; i++)
    {
        if (input[i] > 0)
            output[i] = input[i];
    }

    return output;
}

vector<float> reluVectorBackward(
    const vector<float>& input,
    const vector<float>& dout
)
{
    // relu backward just needs to know which input values were > 0, 
    // so it can route the gradient
    int n = input.size();
    vector<float> dx(n, 0.0f);

    for (int i = 0; i < n; i++)
    {
        if (input[i] > 0)
            dx[i] = dout[i];
    }

    return dx;
}

vector<vector<vector<vector<float>>>> relu3DForward_batch(
    const vector<vector<vector<vector<float>>>>& input
)
{
    int batch = input.size();
    int C = input[0].size();
    int H = input[0][0].size();
    int W = input[0][0][0].size();

    vector<vector<vector<vector<float>>>> output(
        batch, vector<vector<vector<float>>>(C, vector<vector<float>>(H, vector<float>(W, 0.0f)))
    );

    vector<future<vector<vector<vector<float>>>>> futures;
    futures.reserve(batch);

    for (int b = 0; b < batch; b++) {
        futures.push_back(std::async(std::launch::async, [&input](int idx) {
            int C_loc = input[idx].size();
            int H_loc = input[idx][0].size();
            int W_loc = input[idx][0][0].size();

            vector<vector<vector<float>>> out(C_loc, vector<vector<float>>(H_loc, vector<float>(W_loc, 0.0f)));

            for (int c = 0; c < C_loc; c++) {
                for (int i = 0; i < H_loc; i++) {
                    for (int j = 0; j < W_loc; j++) {
                        if (input[idx][c][i][j] > 0)
                            out[c][i][j] = input[idx][c][i][j];
                    }
                }
            }

            return out;
        }, b));
    }

    for (int b = 0; b < batch; b++) {
        output[b] = futures[b].get();
    }

    return output;
}

vector<vector<vector<float> > > relu3DForward(
    const vector<vector<vector<float> > >& input
)
{
    int C = input.size();
    int H = input[0].size();
    int W = input[0][0].size();

    vector<vector<vector<float> > > output(
        C, vector<vector<float> >(H, vector<float>(W, 0.0f))
    );

    for (int c = 0; c < C; c++)
    {
        for (int i = 0; i < H; i++)
        {
            for (int j = 0; j < W; j++)
            {
                if (input[c][i][j] > 0)
                    output[c][i][j] = input[c][i][j];
            }
        }
    }

    return output;
}

vector<vector<vector<float> > > relu3DBackward(
    const vector<vector<vector<float> > >& input,
    const vector<vector<vector<float> > >& dout
)
{
    int C = input.size();
    int H = input[0].size();
    int W = input[0][0].size();

    vector<vector<vector<float> > > dx(
        C, vector<vector<float> >(H, vector<float>(W, 0.0f))
    );

    for (int c = 0; c < C; c++)
    {
        for (int i = 0; i < H; i++)
        {
            for (int j = 0; j < W; j++)
            {
                if (input[c][i][j] > 0)
                    dx[c][i][j] = dout[c][i][j];
            }
        }
    }

    return dx;
}

// FIX #1: Initialize max_l to first element, not 0
vector<float> softmax(const vector<float>& logits) {
    int n = logits.size();
    vector<float> probs(n);

    if(n == 0) return probs;

    float max_l = logits[0];  // FIXED: Was 0.0f, now logits[0]
    for(int i = 1; i < n; i++) {
        if (logits[i] > max_l) {
            max_l = logits[i];
        }
    }
    
    
    float sum = 0.0f;
    for(int i = 0; i < n; i++) {
        float exp_val = exp(logits[i] - max_l);
        probs[i] = exp_val;
        sum += probs[i];
    }

    for(int i = 0; i < n; i++) {
        probs[i] /= sum;
    }

    return probs;
}

float crossEntropyLoss(
    const vector<float>& probs,
    int target
) {
    float prob = probs[target];
    float loss = -log(prob);
    return loss;
}

float softmaxCrossEntropyForward(
    const vector<float>& logits,
    int target,
    vector<float>& probs
) {
    probs = softmax(logits);
    return crossEntropyLoss(probs, target);
}

vector<float> softmaxCrossEntropyBackward(
    const vector<float>& probs,
    int target_class,
    int batch_size=1
) {
    vector<float> d_logits = probs;
    d_logits[target_class] -= 1.0f;

    // FIX: Do NOT divide by batch_size here. Each sample's gradient should be independent.
    // Averaging happens in the weight update step.
    // for (size_t i = 0; i < d_logits.size(); i++) {
    //     d_logits[i] /= batch_size;
    // }

    return d_logits;
}

vector<vector<vector<float>>> Pad3D(const vector<vector<vector<float>>> &input, int padding)
{
    int C = input.size();
    int H = input[0].size();
    int W = input[0][0].size();

    vector<vector<vector<float>>> padded_vec(C, vector<vector<float>>(H + 2 * padding, vector<float>(W + 2 * padding, 0.0f)));

    for (int c = 0; c < C; c++)
    {
        for (int i = 0; i < H; i++)
        {
            for (int j = 0; j < W; j++)
            {
                padded_vec[c][i + padding][j + padding] = input[c][i][j];
            }
        }
    }

    return padded_vec;
}

vector<vector<vector<float>>> Conv2D_forward(const vector<vector<vector<float>>> &input, const vector<vector<vector<vector<float>>>> &kernel, const vector<float> &bias, int stride, int padding)
{
    vector<vector<vector<float>>> X = Pad3D(input, padding);

    int C_in = X.size();
    int H = X[0].size();
    int W = X[0][0].size();
    int C_out = kernel.size();
    int K = kernel[0][0].size();

    int H_out = floor((H - K) / stride) + 1;
    int W_out = floor((W - K) / stride) + 1;

    vector<vector<vector<float>>> conv_output(C_out, vector<vector<float>>(H_out, vector<float>(W_out, 0.0f)));

    for (int co = 0; co < C_out; co++)
    {
        for (int ci = 0; ci < C_in; ci++)
        {
            for (int i = 0; i < H_out; i++)
            {
                for (int j = 0; j < W_out; j++)
                {
                    for (int ki = 0; ki < K; ki++)
                    {
                        for (int kj = 0; kj < K; kj++)
                        {
                            conv_output[co][i][j] += X[ci][i * stride + ki][j * stride + kj] * kernel[co][ci][ki][kj];
                        }
                    }
                }
            }
        }
        for (int i = 0; i < H_out; i++)
        {
            for (int j = 0; j < W_out; j++)
            {
                conv_output[co][i][j] += bias[co];
            }
        }
    }
    return conv_output;
}

vector<vector<vector<vector<float>>>> Conv2D_forward_batch(
    const vector<vector<vector<vector<float>>>>& input,
    const vector<vector<vector<vector<float>>>>& kernel,
    const vector<float>& bias,
    int stride,
    int padding
)
{
    int batch = input.size();
    vector<vector<vector<vector<float>>>> batch_output(batch);

    vector<future<vector<vector<vector<float>>>>> futures;
    futures.reserve(batch);

    for (int b = 0; b < batch; b++) {
        // source: https://www.geeksforgeeks.org/cpp/std-future-in-cpp/
        futures.push_back(std::async(std::launch::async, [&input, &kernel, &bias, stride, padding](int idx) -> vector<vector<vector<float>>> {
            return Conv2D_forward(input[idx], kernel, bias, stride, padding);
        }, b));
    }

    for (int b = 0; b < batch; b++) {
        batch_output[b] = futures[b].get();
    }

    return batch_output;
}

vector<float> Conv2D_backward_bias(const vector<vector<vector<float>>>& dL_dY) {
    int C_out = dL_dY.size();
    int H_out = dL_dY[0].size();
    int W_out = dL_dY[0][0].size();

    vector<float> dL_db(C_out, 0.0f);

    for (int co = 0; co < C_out; co++)
        for (int i = 0; i < H_out; i++)
            for (int j = 0; j < W_out; j++)
                dL_db[co] += dL_dY[co][i][j];

    return dL_db;
}

vector<vector<float>> globalAvgPool3D_batch(const vector<vector<vector<vector<float>>>>& input) {
    int batch = input.size();
    int C = input[0].size();
    if (C == 0) return vector<vector<float>>();
    
    int H = input[0][0].size();
    int W = input[0][0][0].size();
    int HW = H * W;
    
    vector<vector<float>> output(batch, vector<float>(C, 0.0f));

    vector<future<vector<float>>> futures;
    futures.reserve(batch);

    for (int b = 0; b < batch; b++) {
        futures.push_back(std::async(std::launch::async, [&input, C, H, W, HW](int idx) {
            vector<float> out(C, 0.0f);
            for (int c = 0; c < C; c++) {
                float sum = 0.0f;
                for (int h = 0; h < H; h++) {
                    for (int w = 0; w < W; w++) {
                        sum += input[idx][c][h][w];
                    }
                }
                out[c] = sum / HW;
            }
            return out;
        }, b));
    }

    for (int b = 0; b < batch; b++) {
        output[b] = futures[b].get();
    }

    return output;
}

vector<float> globalAvgPool3D(const vector<vector<vector<float>>>& input) {
    int C = input.size();
    if (C == 0) return vector<float>();
    
    int H = input[0].size();
    int W = input[0][0].size();
    int HW = H * W;
    
    vector<float> output(C, 0.0f);
    
    for (int c = 0; c < C; c++) {
        float sum = 0.0f;
        for (int h = 0; h < H; h++) {
            for (int w = 0; w < W; w++) {
                sum += input[c][h][w];
            }
        }
        output[c] = sum / HW;
    }
    
    return output;
}

vector<float> loadWeightsFromFile(const string& filename) {
    vector<float> weights;
    std::ifstream file(filename);
    
    if (!file.is_open()) {
        cerr << "Error: Cannot open file " << filename << endl;
        return weights;
    }
    
    float val;
    while (file >> val) {
        weights.push_back(val);
    }
    
    file.close();
    
    if (weights.empty()) {
        cerr << "Warning: No weights loaded from " << filename << endl;
    }
    
    return weights;
}

vector<vector<vector<vector<float>>>> loadConvKernel(const string& filename, int C_out, int C_in, int K) {
    vector<float> flatWeights = loadWeightsFromFile(filename);
    
    vector<vector<vector<vector<float>>>> kernel(C_out,
        vector<vector<vector<float>>>(C_in,
            vector<vector<float>>(K,
                vector<float>(K, 0.0f))));
    
    size_t idx = 0;
    for (int co = 0; co < C_out; co++) {
        for (int ci = 0; ci < C_in; ci++) {
            for (int k_h = 0; k_h < K; k_h++) {
                for (int k_w = 0; k_w < K; k_w++) {
                    if (idx < flatWeights.size()) {
                        kernel[co][ci][k_h][k_w] = flatWeights[idx++];
                    }
                }
            }
        }
    }
    
    return kernel;
}

vector<vector<float>> loadDenseWeights(const string& filename, int in_dim, int out_dim) {
    vector<float> flatWeights = loadWeightsFromFile(filename);
    
    vector<vector<float>> weights(in_dim, vector<float>(out_dim, 0.0f));
    
    size_t idx = 0;
    for (int i = 0; i < in_dim; i++) {
        for (int j = 0; j < out_dim; j++) {
            if (idx < flatWeights.size()) {
                weights[i][j] = flatWeights[idx++];
            }
        }
    }
    
    return weights;
}

struct PretrainedWeights {
    vector<vector<vector<vector<float>>>> conv1_kernel;
    vector<float> conv1_bias;
    
    vector<vector<vector<vector<float>>>> conv2_kernel;
    vector<float> conv2_bias;
    
    vector<vector<vector<vector<float>>>> conv3_kernel;
    vector<float> conv3_bias;
    
    vector<vector<vector<vector<float>>>> conv4_kernel;
    vector<float> conv4_bias;
    
    vector<vector<float>> fc1_weights;
    vector<float> fc1_bias;
    
    vector<vector<float>> fc2_weights;
    vector<float> fc2_bias;
    
    int num_classes;
};

PretrainedWeights loadPretrainedWeights(int num_classes) {
    PretrainedWeights weights;
    weights.num_classes = num_classes;
    
    // FIX: Choose weights directory based on available data
    string weights_dir;
    if (num_classes <= 10) {
        weights_dir = "Weights_10_classes";
    } else {
        weights_dir = "Weights_100_classes";
    }
    
    cerr << "Loading pretrained weights from: " << weights_dir << " for " << num_classes << " classes" << endl;
    
    weights.conv1_kernel = loadConvKernel(weights_dir + "/features_0_weight.txt", 128, 3, 5);
    weights.conv1_bias = loadWeightsFromFile(weights_dir + "/features_0_bias.txt");
    
    weights.conv2_kernel = loadConvKernel(weights_dir + "/features_2_weight.txt", 256, 128, 5);
    weights.conv2_bias = loadWeightsFromFile(weights_dir + "/features_2_bias.txt");
    
    weights.conv3_kernel = loadConvKernel(weights_dir + "/features_5_weight.txt", 256, 256, 3);
    weights.conv3_bias = loadWeightsFromFile(weights_dir + "/features_5_bias.txt");
    
    weights.conv4_kernel = loadConvKernel(weights_dir + "/features_7_weight.txt", 256, 256, 3);
    weights.conv4_bias = loadWeightsFromFile(weights_dir + "/features_7_bias.txt");
    
    weights.fc1_weights = loadDenseWeights(weights_dir + "/fc_0_weight.txt", 256, 256);
    weights.fc1_bias = loadWeightsFromFile(weights_dir + "/fc_0_bias.txt");
    
    // FIX: Load full fc2 weights from disk but only keep the needed classes
    vector<vector<float>> fc2_full = loadDenseWeights(weights_dir + "/fc_2_weight.txt", 256, 100);  // Always load 100
    vector<float> fc2_bias_full = loadWeightsFromFile(weights_dir + "/fc_2_bias.txt");  // Always load 100
    
    // Now trim to the actual number of classes
    weights.fc2_weights.assign(fc2_full.size(), vector<float>(num_classes));
    for (size_t i = 0; i < fc2_full.size(); i++) {
        for (int j = 0; j < num_classes && j < (int)fc2_full[i].size(); j++) {
            weights.fc2_weights[i][j] = fc2_full[i][j];
        }
    }
    
    weights.fc2_bias.assign(fc2_bias_full.begin(), fc2_bias_full.begin() + fmin(num_classes, (int)fc2_bias_full.size()));
    
    cerr << "Loaded weights: fc2 output size = " << weights.fc2_weights[0].size() << ", fc2_bias size = " << weights.fc2_bias.size() << endl;
    
    return weights;
}

// Adam Trainer for batch training
class AdamTrainer {
public:
    PretrainedWeights weights;
    int num_classes;
    float learning_rate;
    int timestep;
    
    // fc layers
    vector<vector<float>> m_fc2_w, v_fc2_w;
    vector<float> m_fc2_b, v_fc2_b;
    vector<vector<float>> m_fc1_w, v_fc1_w;
    vector<float> m_fc1_b, v_fc1_b;
    
    // FIX #2: Add mutex for thread-safe gradient accumulation
    mutex grad_mutex;
    
    // gradients for batch
    vector<vector<float>> grad_fc2_w, grad_fc1_w;
    vector<float> grad_fc2_b, grad_fc1_b;
    
    // stored activations for backward pass
    vector<vector<vector<float>>> stored_conv1_out, stored_relu1_out, stored_pool1_out;
    vector<vector<vector<float>>> stored_conv2_out, stored_relu2_out, stored_pool2_out;
    vector<vector<vector<float>>> stored_conv3_out, stored_relu3_out;
    vector<vector<vector<float>>> stored_conv4_out, stored_relu4_out, stored_pool3_out;
    vector<float> stored_gap_out, stored_fc1_out, stored_fc1_relu;
    vector<float> stored_logits;
    int stored_target_label;
    vector<float> stored_probs;
    
    // stored activations for batch processing
    int current_batch_size;
    vector<vector<float>> batch_stored_gap_out;
    vector<vector<float>> batch_stored_fc1_out;
    vector<vector<float>> batch_stored_fc1_relu;
    vector<vector<float>> batch_stored_logits; 
    vector<int> batch_stored_target_labels;
    vector<vector<float>> batch_stored_probs;  
    
    float beta1, beta2, epsilon;
    
    // FIX: Track batch size for gradient averaging in weight update
    int last_batch_size_for_update;
    
    AdamTrainer(int num_classes_, float lr = 0.001f) : num_classes(num_classes_), learning_rate(lr), timestep(0), beta1(0.9f), beta2(0.999f), epsilon(1e-8f), last_batch_size_for_update(1) {
        weights = loadPretrainedWeights(num_classes);
        
        // Initialising weights
        m_fc2_w.assign(weights.fc2_weights.size(), vector<float>(weights.fc2_weights[0].size(), 0.0f));
        v_fc2_w.assign(weights.fc2_weights.size(), vector<float>(weights.fc2_weights[0].size(), 0.0f));
        m_fc2_b.assign(weights.fc2_bias.size(), 0.0f);
        v_fc2_b.assign(weights.fc2_bias.size(), 0.0f);
        
        m_fc1_w.assign(weights.fc1_weights.size(), vector<float>(weights.fc1_weights[0].size(), 0.0f));
        v_fc1_w.assign(weights.fc1_weights.size(), vector<float>(weights.fc1_weights[0].size(), 0.0f));
        m_fc1_b.assign(weights.fc1_bias.size(), 0.0f);
        v_fc1_b.assign(weights.fc1_bias.size(), 0.0f);
        
        // Initialising grad
        grad_fc2_w.assign(weights.fc2_weights.size(), vector<float>(weights.fc2_weights[0].size(), 0.0f));
        grad_fc2_b.assign(weights.fc2_bias.size(), 0.0f);
        grad_fc1_w.assign(weights.fc1_weights.size(), vector<float>(weights.fc1_weights[0].size(), 0.0f));
        grad_fc1_b.assign(weights.fc1_bias.size(), 0.0f);
    }
    
    pair<float, int> forward_step(
        const vector<float>& image_pixels_normalized,
        int channels, int height, int width,
        int target_label
    ) {
        // image is normalized on Python side
        vector<vector<vector<float>>> image(channels, vector<vector<float>>(height, vector<float>(width, 0.0f)));
        for (int c = 0; c < channels; ++c) {
            for (int h = 0; h < height; ++h) {
                for (int w = 0; w < width; ++w) {
                    int idx = c * height * width + h * width + w;
                    image[c][h][w] = image_pixels_normalized[idx];
                }
            }
        }
        
        // Forward pass
        stored_conv1_out = Conv2D_forward(image, weights.conv1_kernel, weights.conv1_bias, 1, 2);
        stored_relu1_out = relu3DForward(stored_conv1_out);
        stored_pool1_out = maxPool2D(stored_relu1_out, 2, 2, 2);
        
        stored_conv2_out = Conv2D_forward(stored_pool1_out, weights.conv2_kernel, weights.conv2_bias, 1, 2);
        stored_relu2_out = relu3DForward(stored_conv2_out);
        stored_pool2_out = maxPool2D(stored_relu2_out, 2, 2, 2);
        
        stored_conv3_out = Conv2D_forward(stored_pool2_out, weights.conv3_kernel, weights.conv3_bias, 1, 1);
        stored_relu3_out = relu3DForward(stored_conv3_out);
        
        stored_conv4_out = Conv2D_forward(stored_relu3_out, weights.conv4_kernel, weights.conv4_bias, 1, 1);
        stored_relu4_out = relu3DForward(stored_conv4_out);
        
        stored_pool3_out = maxPool2D(stored_relu4_out, 2, 2, 2);
        stored_gap_out = globalAvgPool3D(stored_pool3_out);
        
        stored_fc1_out = denseForward(stored_gap_out, weights.fc1_weights, weights.fc1_bias);
        stored_fc1_relu = reluVectorForward(stored_fc1_out);
        
        stored_logits = denseForward(stored_fc1_relu, weights.fc2_weights, weights.fc2_bias);
        
        // Loss
        stored_target_label = target_label;
        float loss = softmaxCrossEntropyForward(stored_logits, target_label, stored_probs);
        
        // Accuracy
        int pred_class = 0;
        float max_prob = stored_probs[0];
        for (size_t i = 1; i < stored_probs.size(); i++) {
            if (stored_probs[i] > max_prob) {
                max_prob = stored_probs[i];
                pred_class = i;
            }
        }
        int correct = (pred_class == target_label) ? 1 : 0;
        
        return {loss, correct};
    }
    
    void backward_step(int batch_size) {
        vector<float> d_logits = softmaxCrossEntropyBackward(stored_probs, stored_target_label, batch_size);
        
        vector<float> d_fc1_relu;
        vector<vector<float>> d_fc2_w;
        vector<float> d_fc2_b;
        denseBackward(stored_fc1_relu, weights.fc2_weights, d_logits, d_fc1_relu, d_fc2_w, d_fc2_b);
        
        for (size_t i = 0; i < grad_fc2_w.size(); i++) {
            for (size_t j = 0; j < grad_fc2_w[0].size(); j++) {
                grad_fc2_w[i][j] += d_fc2_w[i][j];
            }
        }
        for (size_t i = 0; i < grad_fc2_b.size(); i++) {
            grad_fc2_b[i] += d_fc2_b[i];
        }
        
        vector<float> d_fc1_out = reluVectorBackward(stored_fc1_out, d_fc1_relu);
        
        vector<float> d_gap_out;
        vector<vector<float>> d_fc1_w;
        vector<float> d_fc1_b;
        denseBackward(stored_gap_out, weights.fc1_weights, d_fc1_out, d_gap_out, d_fc1_w, d_fc1_b);
        
        for (size_t i = 0; i < grad_fc1_w.size(); i++) {
            for (size_t j = 0; j < grad_fc1_w[0].size(); j++) {
                grad_fc1_w[i][j] += d_fc1_w[i][j];
            }
        }
        for (size_t i = 0; i < grad_fc1_b.size(); i++) {
            grad_fc1_b[i] += d_fc1_b[i];
        }
    }
    
    pair<float, int> train_step(
        const vector<float>& image_pixels_normalized,
        int channels, int height, int width,
        int target_label,
        int batch_size
    ) {
        auto [loss, correct] = forward_step(image_pixels_normalized, channels, height, width, target_label);
        backward_step(batch_size);
        return {loss, correct};
    }
    
    // FIX #3: Improved batch processing - pre-allocate storage BEFORE parallel execution
    pair<vector<float>, vector<int>> forward_step_batch(
        const vector<vector<float>>& batch_images_pixels_normalized,
        const vector<int>& batch_channels,
        const vector<int>& batch_heights,
        const vector<int>& batch_widths,
        const vector<int>& batch_target_labels
    ) {
        int batch_size = batch_images_pixels_normalized.size();
        current_batch_size = batch_size;
        
        vector<float> losses(batch_size);
        vector<int> corrects(batch_size);
        
        // convert batch images to proper format (batch, C, H, W)
        vector<vector<vector<vector<float>>>> batch_images(batch_size);
        for (int b = 0; b < batch_size; b++) {
            int channels = batch_channels[b];
            int height = batch_heights[b];
            int width = batch_widths[b];
            
            vector<vector<vector<float>>> image(channels, vector<vector<float>>(height, vector<float>(width, 0.0f)));
            for (int c = 0; c < channels; ++c) {
                for (int h = 0; h < height; ++h) {
                    for (int w = 0; w < width; ++w) {
                        image[c][h][w] = batch_images_pixels_normalized[b][c * height * width + h * width + w];
                    }
                }
            }
            batch_images[b] = image;
        }
        
        // batched forward pass
        auto conv1_out = Conv2D_forward_batch(batch_images, weights.conv1_kernel, weights.conv1_bias, 1, 2);
        auto relu1_out = relu3DForward_batch(conv1_out);
        auto pool1_out = maxPool2D_batch(relu1_out, 2, 2, 2);
        
        auto conv2_out = Conv2D_forward_batch(pool1_out, weights.conv2_kernel, weights.conv2_bias, 1, 2);
        auto relu2_out = relu3DForward_batch(conv2_out);
        auto pool2_out = maxPool2D_batch(relu2_out, 2, 2, 2);
        
        auto conv3_out = Conv2D_forward_batch(pool2_out, weights.conv3_kernel, weights.conv3_bias, 1, 1);
        auto relu3_out = relu3DForward_batch(conv3_out);
        
        auto conv4_out = Conv2D_forward_batch(relu3_out, weights.conv4_kernel, weights.conv4_bias, 1, 1);
        auto relu4_out = relu3DForward_batch(conv4_out);
        
        auto pool3_out = maxPool2D_batch(relu4_out, 2, 2, 2);
        auto gap_out = globalAvgPool3D_batch(pool3_out);
        
        // PRE-ALLOCATE storage for batch BEFORE parallel processing
        int fc1_dim = weights.fc1_bias.size();
        int num_classes_local = weights.fc2_bias.size();

        batch_stored_gap_out = gap_out;
        batch_stored_fc1_out.assign(batch_size, vector<float>(fc1_dim));
        batch_stored_fc1_relu.assign(batch_size, vector<float>(fc1_dim));
        batch_stored_logits.assign(batch_size, vector<float>(num_classes_local));
        batch_stored_target_labels = batch_target_labels;
        batch_stored_probs.assign(batch_size, vector<float>(num_classes_local));

        // fc layers in parallel across the batch
        vector<future<void>> futures;
        futures.reserve(batch_size);

        for (int b = 0; b < batch_size; b++) {
            futures.push_back(std::async(std::launch::async, [&, b]() {
                vector<float> gap_vec = gap_out[b];

                auto fc1_out = denseForward(gap_vec, weights.fc1_weights, weights.fc1_bias);
                auto fc1_relu = reluVectorForward(fc1_out);
                auto logits = denseForward(fc1_relu, weights.fc2_weights, weights.fc2_bias);

                // store for backward pass (now safe - memory pre-allocated)
                batch_stored_fc1_out[b] = fc1_out;
                batch_stored_fc1_relu[b] = fc1_relu;
                batch_stored_logits[b] = logits;

                // loss and accuracy
                vector<float> probs = softmax(logits);
                batch_stored_probs[b] = probs;

                float loss = crossEntropyLoss(probs, batch_target_labels[b]);
                losses[b] = loss;

                int pred_class = 0;
                float max_prob = probs[0];
                for (size_t i = 1; i < probs.size(); i++) {
                    if (probs[i] > max_prob) {
                        max_prob = probs[i];
                        pred_class = i;
                    }
                }
                corrects[b] = (pred_class == batch_target_labels[b]) ? 1 : 0;
            }));
        }

        for (int b = 0; b < batch_size; b++) {
            futures[b].get();
        }
        
        return {losses, corrects};
    }
    
    // FIX #4: Add thread-safe gradient accumulation using mutex
    void backward_step_batch(int batch_size) {
        // FIX: Store batch size for use in weight update
        last_batch_size_for_update = batch_size;
        
        // Use parallel processing but with thread-safe gradient accumulation
        vector<future<void>> futures;
        futures.reserve(current_batch_size);
        
        for (int b = 0; b < current_batch_size; b++) {
            futures.push_back(std::async(std::launch::async, [&, b]() {
                vector<float> d_logits = softmaxCrossEntropyBackward(
                    batch_stored_probs[b],
                    batch_stored_target_labels[b],
                    batch_size
                );
                
                vector<float> d_fc1_relu;
                vector<vector<float>> d_fc2_w;
                vector<float> d_fc2_b;
                denseBackward(batch_stored_fc1_relu[b], weights.fc2_weights, d_logits, d_fc1_relu, d_fc2_w, d_fc2_b);
                
                vector<float> d_fc1_out = reluVectorBackward(batch_stored_fc1_out[b], d_fc1_relu);
                
                vector<float> d_gap_out;
                vector<vector<float>> d_fc1_w;
                vector<float> d_fc1_b;
                denseBackward(batch_stored_gap_out[b], weights.fc1_weights, d_fc1_out, d_gap_out, d_fc1_w, d_fc1_b);
                
                // Thread-safe gradient accumulation
                {
                    lock_guard<mutex> lock(grad_mutex);
                    
                    for (size_t i = 0; i < grad_fc2_w.size(); i++) {
                        for (size_t j = 0; j < grad_fc2_w[0].size(); j++) {
                            grad_fc2_w[i][j] += d_fc2_w[i][j];
                        }
                    }
                    for (size_t i = 0; i < grad_fc2_b.size(); i++) {
                        grad_fc2_b[i] += d_fc2_b[i];
                    }
                    
                    for (size_t i = 0; i < grad_fc1_w.size(); i++) {
                        for (size_t j = 0; j < grad_fc1_w[0].size(); j++) {
                            grad_fc1_w[i][j] += d_fc1_w[i][j];
                        }
                    }
                    for (size_t i = 0; i < grad_fc1_b.size(); i++) {
                        grad_fc1_b[i] += d_fc1_b[i];
                    }
                }
            }));
        }
        
        // Wait for all threads to complete
        for (int b = 0; b < current_batch_size; b++) {
            futures[b].get();
        }
    }
    
    void reset_gradients() {
        for (size_t i = 0; i < grad_fc2_w.size(); i++) {
            for (size_t j = 0; j < grad_fc2_w[0].size(); j++) {
                grad_fc2_w[i][j] = 0.0f;
            }
        }
        for (size_t i = 0; i < grad_fc2_b.size(); i++) {
            grad_fc2_b[i] = 0.0f;
        }
        for (size_t i = 0; i < grad_fc1_w.size(); i++) {
            for (size_t j = 0; j < grad_fc1_w[0].size(); j++) {
                grad_fc1_w[i][j] = 0.0f;
            }
        }
        for (size_t i = 0; i < grad_fc1_b.size(); i++) {
            grad_fc1_b[i] = 0.0f;
        }
    }
    
    void update_weights() {
        timestep++;
        
        float bias_correction1 = 1.0f - pow(beta1, timestep);
        float bias_correction2 = 1.0f - pow(beta2, timestep);
        
        // FIX: Divide accumulated gradients by batch size for averaging
        float batch_scale = 1.0f / fmax(1.0f, (float)last_batch_size_for_update);
        
        // fc2 weights
        for (size_t i = 0; i < weights.fc2_weights.size(); i++) {
            for (size_t j = 0; j < weights.fc2_weights[0].size(); j++) {
                float grad = grad_fc2_w[i][j] * batch_scale;
                m_fc2_w[i][j] = beta1 * m_fc2_w[i][j] + (1.0f - beta1) * grad;
                v_fc2_w[i][j] = beta2 * v_fc2_w[i][j] + (1.0f - beta2) * grad * grad;
                
                float m_hat = m_fc2_w[i][j] / bias_correction1;
                float v_hat = v_fc2_w[i][j] / bias_correction2;
                
                weights.fc2_weights[i][j] -= learning_rate * m_hat / (sqrt(v_hat) + epsilon);
            }
        }
        
        // fc2 bias
        for (size_t i = 0; i < weights.fc2_bias.size(); i++) {
            float grad = grad_fc2_b[i] * batch_scale;
            m_fc2_b[i] = beta1 * m_fc2_b[i] + (1.0f - beta1) * grad;
            v_fc2_b[i] = beta2 * v_fc2_b[i] + (1.0f - beta2) * grad * grad;
            
            float m_hat = m_fc2_b[i] / bias_correction1;
            float v_hat = v_fc2_b[i] / bias_correction2;
            
            weights.fc2_bias[i] -= learning_rate * m_hat / (sqrt(v_hat) + epsilon);
        }
        
        // fc1 weights
        for (size_t i = 0; i < weights.fc1_weights.size(); i++) {
            for (size_t j = 0; j < weights.fc1_weights[0].size(); j++) {
                float grad = grad_fc1_w[i][j] * batch_scale;
                m_fc1_w[i][j] = beta1 * m_fc1_w[i][j] + (1.0f - beta1) * grad;
                v_fc1_w[i][j] = beta2 * v_fc1_w[i][j] + (1.0f - beta2) * grad * grad;
                
                float m_hat = m_fc1_w[i][j] / bias_correction1;
                float v_hat = v_fc1_w[i][j] / bias_correction2;
                
                weights.fc1_weights[i][j] -= learning_rate * m_hat / (sqrt(v_hat) + epsilon);
            }
        }
        
        // fc1 bias
        for (size_t i = 0; i < weights.fc1_bias.size(); i++) {
            float grad = grad_fc1_b[i] * batch_scale;
            m_fc1_b[i] = beta1 * m_fc1_b[i] + (1.0f - beta1) * grad;
            v_fc1_b[i] = beta2 * v_fc1_b[i] + (1.0f - beta2) * grad * grad;
            
            float m_hat = m_fc1_b[i] / bias_correction1;
            float v_hat = v_fc1_b[i] / bias_correction2;
            
            weights.fc1_bias[i] -= learning_rate * m_hat / (sqrt(v_hat) + epsilon);
        }
        
        // FIX #5: Reset gradients after updating weights
        reset_gradients();
    }
};

PYBIND11_MODULE(final_arch, m)
{
    m.doc() = "A CNN model implemented in C++";
    
    py::class_<AdamTrainer>(m, "AdamTrainer")
        .def(py::init<int, float>(),
             py::arg("num_classes"),
             py::arg("learning_rate") = 0.001f)
        .def("forward_step", &AdamTrainer::forward_step,
             py::arg("image_pixels_normalized"),
             py::arg("channels"),
             py::arg("height"),
             py::arg("width"),
             py::arg("target_label"))
        .def("backward_step", &AdamTrainer::backward_step,
             py::arg("batch_size"))
        .def("forward_step_batch", &AdamTrainer::forward_step_batch,
             py::arg("batch_images_pixels_normalized"),
             py::arg("batch_channels"),
             py::arg("batch_heights"),
             py::arg("batch_widths"),
             py::arg("batch_target_labels"))
        .def("backward_step_batch", &AdamTrainer::backward_step_batch,
             py::arg("batch_size"))
        .def("train_step", &AdamTrainer::train_step,
             py::arg("image_pixels_normalized"),
             py::arg("channels"),
             py::arg("height"),
             py::arg("width"),
             py::arg("target_label"),
             py::arg("batch_size"))
        .def("update_weights", &AdamTrainer::update_weights)
        .def("reset_gradients", &AdamTrainer::reset_gradients);
}