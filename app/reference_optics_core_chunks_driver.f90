program reference_optics_core_chunks_driver
  use sklearn_optics,only:optics,optics_graph_result,compute_optics_graph
  use sklearn_common,only:dp
  use sklearn_sparse,only:csr_matrix,csr_from_arrays
  implicit none
  integer::ios
  do
    call request(ios)
    if(ios<0)exit
  end do
contains
  subroutine request(ios)
    integer,intent(out)::ios
    type(optics)::model
    type(optics_graph_result)::graph
    type(csr_matrix)::x
    integer::n,p,nz,operation,pc
    integer,allocatable::ptr(:),col(:),labels(:)
    real(dp),allocatable::data(:)
    read(*,*,iostat=ios)n,p,nz,operation
    if(ios<0)return
    if(ios/=0)error stop 'invalid sparse optics input'
    read(*,*)model%min_samples,model%min_samples_fraction,model%max_eps,model%xi, &
      model%min_cluster_size,model%min_cluster_fraction,model%eps,model%p,pc,model%working_memory
    read(*,*)model%metric,model%cluster_method
    model%predecessor_correction=pc==1
    allocate(ptr(n+1),col(nz),data(nz));read(*,*)ptr;read(*,*)col;read(*,*)data
    x=csr_from_arrays(n,p,ptr,col,data)
    if(operation<2)then
      if(operation==0)then
        graph=compute_optics_graph(x,model%min_samples,model%max_eps,model%metric,model%p,model%working_memory)
      else
        graph=compute_optics_graph(x,model%min_samples_fraction,model%max_eps,model%metric,model%p,model%working_memory)
      end if
      call vector('ordering',real(graph%ordering,dp));call vector('predecessor',real(graph%predecessor,dp))
      call vector('core',graph%core_distances);call vector('reachability',graph%reachability)
      call vector('meta',real([graph%min_samples,merge(1,0,graph%all_unreachable)],dp))
      call vector('chunks',real([graph%core_batch_rows,graph%core_batches, &
        merge(1,0,graph%core_memory_exceeded)],dp))
    else
      if(operation==3)then
        labels=model%fit_predict(x);call vector('fit_predict',real(labels,dp))
      else
        call model%fit(x)
      end if
      call vector('ordering',real(model%ordering_,dp));call vector('predecessor',real(model%predecessor_,dp))
      call vector('core',model%core_distances_);call vector('reachability',model%reachability_)
      call vector('labels',real(model%labels_,dp))
      call vector('hierarchy',real(reshape(model%cluster_hierarchy_,[size(model%cluster_hierarchy_)]),dp))
      call vector('meta',real([model%n_features_in_,model%min_samples_,model%min_cluster_size_],dp))
      call vector('chunks',real([model%core_batch_rows_,model%n_core_batches_, &
        merge(1,0,model%core_memory_exceeded_)],dp))
    end if
    print '(a)','END'
  end subroutine
  subroutine vector(name,a)
    character(*),intent(in)::name
    real(dp),intent(in)::a(:)
    write(*,'(a,1x,*(es25.16e3,1x))')name,a
  end subroutine
end program
