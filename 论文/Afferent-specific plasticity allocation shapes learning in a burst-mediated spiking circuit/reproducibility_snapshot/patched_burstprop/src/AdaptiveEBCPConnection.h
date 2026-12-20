//
//  AdaptiveEBCPConnection.h
//  
//
//  Created by Alexandre Payeur on 5/13/19.
//

#ifndef AdaptiveEBCPCONNECTION_H_
#define AdaptiveEBCPCONNECTION_H_

#include "auryn_definitions.h"
#include "AurynVector.h"
#include "DuplexConnection.h"
#include "Trace.h"
#include "LinearTrace.h"
#include "SpikeDelay.h"
#include "EBCPConnection.h"
#include "tonic_kernel_593330.h"

namespace auryn {
    
    /*! \brief Plastic connection that depends on presynaptic events,
     *  and postsynaptic events and bursts. Differ from EBCPConnection by
     *  the fact that A_plus and A_minus are activity-dependent.
     *
     *  Implements a learning rule derived from the BCP connection class learning
     *  rule. Here, only presynaptic events (as opposed to whole spike trains) are
     *  taken into account.
     */
    
    class AdaptiveEBCPConnection : public EBCPConnection
    {
        protected:
            int tonic_mode_ = 0;
            double tonic_delta_ = 0.;
            bool tonic_event_ = false;
            bool tonic_second_ = false;
            AdaptiveEBCPConnection* tonic_peer_ = nullptr;
            std::vector<double> tonic_cache_;
            Trace * tr_event_aux; // to avoid using the most recent event for burst-mediatied potentiation
            void compute_burst_rate();
            AurynWeight on_pre(NeuronID post);
            void propagate_backward(const NeuronID translated_post, const AurynState valence);

        public:
            int signed_polarity593378 = 1;
            unsigned long long signed_flip_calls593378 = 0;
            void restore_weights593368(const std::vector<AurynWeight>& v) {
                if(v.size()!=w->get_nonzero()) throw std::runtime_error("weight size mismatch");
                for(auto x:v) if(!std::isfinite(x)) throw std::runtime_error("nonfinite weight");
                std::copy(v.begin(),v.end(),w->get_data_begin());
            }
            std::vector<AurynWeight> snapshot_weights593337() {
                return std::vector<AurynWeight>(w->get_data_begin(),w->get_data_begin()+w->get_nonzero());
            }
            unsigned long long tonic_count_ = 0;
            double tonic_mass_ = 0.;
            unsigned long long tonic_clips_ = 0;
            void configure_tonic(int mode, double delta, AdaptiveEBCPConnection* peer, bool second) {
                tonic_mode_=mode; tonic_delta_=delta; tonic_peer_=peer; tonic_second_=second;
                tonic_cache_.assign(src->get_vector_size(), 0.);
            }
            AdaptiveEBCPConnection(SpikingGroup * source,
                                   NeuronGroup * destination,
                                   TransmitterType transmitter=GLUT);
        
            AdaptiveEBCPConnection(SpikingGroup * source,
                                   NeuronGroup * destination,
                                   TransmitterType transmitter,
                                   AurynFloat eta,
                                   AurynFloat maxweight,
                                   AurynFloat tau_pre);
        
            AdaptiveEBCPConnection(SpikingGroup * source,
                                   NeuronGroup * destination,
                                   AurynWeight weight,
                                   AurynFloat sparseness=0.05,
                                   AurynFloat eta=1e-3,
                                   AurynFloat maxweight=1.,
                                   AurynFloat tau_pre=20.e-3,
                                   TransmitterType transmitter=GLUT,
                                   string name = "AdaptiveEBCPConnection" );
        
            virtual ~AdaptiveEBCPConnection();
            virtual void finalize();
            void free();
            virtual void propagate();
            virtual void evolve();
            void set_post_trace_event_tau(AurynFloat x);
            void set_post_trace_burst_tau(AurynFloat x);


    };
    
}

#endif /*AdaptiveEBCPCONNECTION_H_*/
