//
//  TransmitBurstConnection.h
//  
//
//  Created by Alexandre Payeur on 3/4/19.
//

#ifndef TRANSMITBURSTCONNECTION_H_
#define TRANSMITBURSTCONNECTION_H_

#include "auryn_definitions.h"
#include "AurynVector.h"
#include "SparseConnection.h"
#include "Trace.h"
#include "LinearTrace.h"
#include "feedback_window_593341.h"


namespace auryn {

    /*! \class TransmitBurstConnection
     *  \brief Connection that transmit presynaptic bursts.
     *
     *  This synaptic connection extracts bursts from the presynaptic
     *  spike trains and propagates them to the postsynaptic targets.
     *  Isolated spikes (i.e., not part of a burst)
     *  are ignored and not propagated. 
     *
     *  \see sim_transmitbursts.cpp
     */
    
    class TransmitBurstConnection : public SparseConnection {
    
    private:
        void init();
        bool reference_enabled593341=false;
        FeedbackWindow593341 reference593341;
        unsigned long blocked593341=0;
        void transmit_weights593341(const NeuronID pre);
        
    protected:
        Trace * tr_pre;
        AurynVector<unsigned short> * burst_state;
        AurynState burst_thr;
        
        /*! \brief Called by the propagate function whenever a
         *  presynaptic burst is detected.
         */
        void propagate_forward(const NeuronID pre);
        
    public:
        
        /*! \brief Constructor that should be used with this class.*/
        TransmitBurstConnection(SpikingGroup * source,
                                NeuronGroup * destination,
                                AurynWeight weight,
                                AurynDouble sparseness=0.05,
                                TransmitterType transmitter=GLUT,
                                string name="TransmitBurstConnection");
        
        /*! \brief The default destructor */
        virtual ~TransmitBurstConnection();
        void free();
        
        /*! \brief Internally used propagate method
         *
         *  This method propagates spikes in the main simulation loop. Should usually not be
         *  called directly by the user.
         */
        virtual void propagate();
        void configure_reference593341(bool enabled, AurynTime ticks) {
            reference_enabled593341=enabled;
            if(enabled) reference593341.configure(ticks);
        }
        void begin_reference593341(AurynTime now) {
            if(reference_enabled593341) reference593341.begin(now);
        }
        void end_reference593341(AurynTime now) {
            if(reference_enabled593341) reference593341.end(now);
        }
        unsigned long recorded593341() const {return reference593341.recorded;}
        unsigned long emitted593341() const {return reference593341.emitted;}
        unsigned long windows593341() const {return reference593341.windows;}
        unsigned long blocked_count593341() const {return blocked593341;}
        
    };
    
}

#endif /* TRANSMITBURSTCONNECTION_H_ */
